"""Per-branch renderers for rebar_api.render, split out by branch.

(The helpers were extracted verbatim; imports they relied on from
rebar_api's namespace are restated here.)

Each helper takes the handle() result dict and status and returns the
chat text for its branch, or None to fall through - the same contract
the inline branches had. Imported back into rebar_api so
`rebar_api._render_b*` paths are unchanged.
"""
import os
import re

from api_text import _date_text, _kv_md, _since, _tidy_fragment
from core_py.shared_words import base_date, next_renewal
from core_py.voice import choose as _voice_choose


def _voice(r, lane, options, *extra):
    """One phrasing for this answer, in the house voice.

    The request travels on the result (handle stamps it), so two ways of
    asking for the same answer can read differently while asking twice the
    same way reads the same. A hand-built result without an ask (tests, the
    MCP structured shape) seeds on the answer's own fields instead - still
    deterministic. Only the sentence frame varies: every fact is filled in
    by the caller after the choice.
    """
    r = r or {}
    context = [r.get("ask") or "", r.get("tool") or "",
               r.get("action") or "", r.get("aggregate") or "",
               r.get("query") or "", r.get("reason") or ""]
    context.extend(str(x) for x in extra if x not in (None, ""))
    return _voice_choose(lane, options, *context)


def _money_text(value, currency):
    """An amount as money: "USD 84.00", or the bare number when the record
    never said what currency it is in (a guessed currency is a wrong answer
    wearing a confident face)."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if currency:
        return "%s %.2f" % (str(currency).strip().upper(), num)
    return "%g" % num


def _currencies(recs):
    """The distinct currencies a record set carries, in stable order."""
    known = []
    for rec in recs or []:
        cur = str((rec or {}).get("currency") or "").strip().upper()
        if cur and cur not in known:
            known.append(cur)
    return sorted(known)


def _unstated(recs):
    """Whether some row never said its currency."""
    return any(not str((rec or {}).get("currency") or "").strip()
               for rec in recs or [])


def _sum_text(recs, money_field, total):
    """A money total that names its currency and never adds USD to EUR.

    A set where every row states the same currency is stated once. A set
    that mixes currencies - or leaves some row's currency unstated beside a
    stated one - is reported per currency, with the unstated rows kept
    apart: folding them into the one known currency would be a guess
    wearing a total's authority. When no row states a currency at all the
    bare number is kept (there is nothing to name).
    """
    known = _currencies(recs)
    if not known:
        return "%g" % total
    if len(known) == 1 and not _unstated(recs):
        # every row states the same currency: one figure, stated once.
        # A bare amount beside it is NOT folded in - the docstring above
        # already promised that, and the shortcut that did fold it turned
        # "10 dollars, 5 euros, 20 dollars" into a confident EUR 35.00
        return _money_text(total, known[0])
    buckets, unstated = {}, 0.0
    for rec in recs or []:
        cur = str((rec or {}).get("currency") or "").strip().upper()
        val = float((rec or {}).get(money_field) or 0)
        if cur:
            buckets[cur] = buckets.get(cur, 0.0) + val
        else:
            unstated += val
    parts = ["%s %.2f" % (cur, buckets[cur]) for cur in sorted(buckets)]
    if unstated:
        parts.append("%g (currency unstated)" % unstated)
    return " + ".join(parts)


def _average_text(recs, money_field, average):
    """An average with its currency; a mixed set is averaged per currency."""
    known = _currencies(recs)
    if not known:
        # no currency was ever stated: keep the two-decimal average the
        # answer has always shown, since there is nothing to name instead
        return "%.2f" % average
    if len(known) == 1 and not _unstated(recs):
        return _money_text(average, known[0])
    buckets = {}
    for rec in recs or []:
        cur = (str((rec or {}).get("currency") or "").strip().upper()
               or "unstated")
        val, n = buckets.get(cur, (0.0, 0))
        buckets[cur] = (val + float((rec or {}).get(money_field) or 0), n + 1)
    parts = []
    for cur in sorted(buckets):
        val, n = buckets[cur]
        if cur == "unstated":
            parts.append("%.2f (currency unstated)" % (val / n))
        else:
            parts.append("%s %.2f" % (cur, val / n))
    return " + ".join(parts)


def _value_text(v):
    """A stored value as a person reads it: "ship it" -> "Ship It".

    Only words that are wholly lower case are touched, so a value that
    already carries its own capitals ("Dr. House", "McDonald", "iPhone")
    keeps them: this is a first-letter fold, not title-casing.
    """
    s = str(v or "")
    if any(ch.isdigit() for ch in s):
        # a quantity ("2 litres") or an identifier ("net5") is a fact, not
        # prose: capitalising it would rewrite the thing it names
        return s
    words = s.split()
    out = []
    for w in words:
        out.append(w[:1].upper() + w[1:] if w and w == w.lower() else w)
    return " ".join(out)


def _cell(v):
    """A plain table cell: no code ticks or bold, so a later read-back of
    the answer (which strips ticks and bold) leaves the value intact.
    Pipes would split the row, so they are flattened too."""
    if v is True:
        return "Yes"
    if v is False:
        return "No"
    s = str(v).replace("\n", " ").replace("|", "/")
    return s


def _engine_label(name):
    """A finding engine's user-facing name.

    The engines are internal functions (`pyflakes_findings`), and a reader
    of the answer should see the tool that did not run (`pyflakes`), not the
    module that wraps it.
    """
    s = re.sub(r"_findings?$", "", str(name or "").strip())
    return s.replace("_", "-") or "unknown"


def _record_view(tool, rec):
    """The record as this answer should show it, never as the store keeps it.

    A subscription that auto-renews is shown with the renewal that is
    actually next; the stored anchor stays untouched, so an edit still
    resolves against what the person wrote.
    """
    one = dict(rec or {})
    if tool == "subscriptions" and one.get("renewal"):
        one["renewal"] = next_renewal(
            one["renewal"],
            one.get("cadence") or one.get("period") or one.get("frequency"),
            base_date())
    return one


def _kv_table(rows, show_counts=False, tool=None):
    """Rows of (record, count) as a markdown table.

    Columns follow _kv_md's order: what the record IS first, then the rest
    alphabetically; valid_from is shown as a date under "Saved since".
    Identical rows are already collapsed, and their count stays hidden: a
    listing answers "what do I have", not "how many times does it repeat".
    An answer that explicitly asks for every mention or source opts in with
    show_counts, and then the count and the record id (the exact citation)
    get their own columns instead of being folded into the name cell.
    """
    rows = list(rows)
    recs = [row[0] for row in rows]
    if tool == "travel" and recs:
        # A trip's title is the place it goes, so a row that never carried a
        # city still knows where it is: fill it from the title. When every
        # city is just the title again the column says nothing twice, so it
        # is dropped rather than printed as "Tokyo | Tokyo".
        filled = []
        for rec in recs:
            one = dict(rec)
            if not str(one.get("city") or "").strip() and one.get("title"):
                one["city"] = one["title"]
            filled.append(one)
        if all(str(r.get("city") or "").strip().lower()
               == str(r.get("title") or "").strip().lower() for r in filled):
            for one in filled:
                one.pop("city", None)
        rows = [(one,) + tuple(row[1:]) for one, row in zip(filled, rows)]
        recs = filled
    lead = [k for k in ("item", "title", "name") if any(k in r for r in recs)]
    keys = []
    pool = set()
    for rec in recs:
        for k, v in rec.items():
            if k == "id" or isinstance(v, (dict, list)):
                continue
            if isinstance(v, (str, int, float)) and str(v) != "":
                pool.add(k)
    for k in lead + [k for k in sorted(pool) if k not in lead]:
        keys.append("Saved since" if k == "valid_from"
                    else "Next renewal" if k == "renewal" else k.title())
    heads = keys + (["Count", "Id"] if show_counts else [])
    out = ["| " + " | ".join(heads) + " |",
           "|" + "---|" * len(heads)]
    empty = 0
    for row in rows:
        rec, count = row[0], row[1]
        ids = row[2] if len(row) > 2 else [rec.get("id", "")]
        cells = []
        for name in keys:
            key = ("valid_from" if name == "Saved since"
                   else "renewal" if name == "Next renewal" else name.lower())
            v = rec.get(key, "")
            if key == "valid_from" or (
                    isinstance(v, str) and len(v) >= 10 and v[4] == "-"
                    and v[7] == "-"):
                v = _date_text(v)
            elif key == "amount" and rec.get("currency"):
                v = _money_text(v, rec.get("currency"))
            elif key in ("item", "title", "name", "city", "who", "location") \
                    and isinstance(v, str) and v:
                v = v[:1].upper() + v[1:]
            cells.append(_cell(v))
        if not any(cells):
            empty += 1
            continue
        if not cells[0].strip() and keys and keys[0].lower() in (
                "title", "item", "name"):
            # A record stored without a name is a record defect, but a blank
            # first cell reads as a broken table: say untitled instead.
            cells[0] = "(untitled)"
        if show_counts:
            cells.extend([str(count),
                          _cell(", ".join(str(i) for i in ids if i))])
        out.append("| " + " | ".join(cells) + " |")
    if empty:
        out.append("*%d empty record%s not shown.*" %
                   (empty, "" if empty == 1 else "s"))
    return "\n".join(out)


def _fact_table(rows, show_counts=False):
    """Facts (title/value records) as a markdown table.

    The saved-since window the line form appends is a column here, not dropped.
    Counts stay hidden unless the question explicitly asked for every mention
    or source, and then they get their own column beside the record id.
    """
    heads = ["Topic", "Value", "Saved since"] + (
        ["Count", "Id"] if show_counts else [])
    out = ["| " + " | ".join(heads) + " |",
           "|" + "---|" * len(heads)]
    for row in rows:
        rec, count = row[0], row[1]
        ids = row[2] if len(row) > 2 else [rec.get("id", "")]
        since = _since(rec)
        since = since[len(" saved since "):] if since.startswith(" saved since ") else ""
        cells = [_cell(rec.get("title", "?")), _cell(_value_text(rec["value"])),
                 _cell(since)]
        if show_counts:
            cells.extend([str(count), _cell(", ".join(str(i) for i in ids if i))])
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _record_table(rows, show_counts=False, tool=None):
    """A markdown table for two or more rows, else None (line form)."""
    if len(rows) < 2 and not show_counts:
        return None
    if all("value" in row[0] for row in rows):
        return _fact_table(rows, show_counts)
    return _kv_table(rows, show_counts, tool)


def _head_body(head, body, note=""):
    """Join a count or total to its rows without a colon over nothing.

    A list gets the colon it promises; a single line gets a full stop and a
    new line; an empty body gets no colon at all.
    """
    if not head:
        return body + note
    if not body:
        return head.rstrip(":") + "." + note
    if "\n" in body:
        return head.rstrip(":") + ":" + note + "\n" + body
    return head.rstrip(":") + "." + note + "\n" + body


def _render_b0(r, st):
    return r.get("reply", "")


def _render_b1(r, st):
    return "Declined - nothing was changed."


_HELP_HEADS = (
    "Here is everything I do - every line is a command you can type:",
    "Here's what I can do - each line is a command you can type:",
    "Everything I do, as commands you can type:",
)


def _render_b2(r, st):
    out = [_voice(r, "help.head", _HELP_HEADS)]
    for c in r.get("card") or []:
        sec = c.get("section", "")
        if "text" in c and "example" not in c:
            out.append("- **%s** - %s" % (sec, c["text"]))
            continue
        ex = '`%s`' % c.get("example", "")
        tail = ""
        if c.get("then"):
            tail += " then `%s`" % c["then"]
        if c.get("end"):
            tail += " | `%s`" % c["end"]
        out.append("- **%s** - %s%s" % (sec, ex, tail))
        if c.get("names"):
            out.append("  tools: %s" % ", ".join(c["names"]))
    return "\n".join(out)


def _render_b3(r, st):
    out = ["Workspace: **%s**." % r.get("user", "?")]
    docs = r.get("docs")
    if docs:
        if "files" in docs:
            out.append("Documents loaded: **%s** (%d files, %.1f KB)."
                       % (docs.get("source"), docs.get("files", 0),
                          (docs.get("bytes") or 0) / 1e3))
        else:
            out.append("Documents registered: **%s** (%s)."
                       % (", ".join(docs.get("source") or []) or "?",
                          docs.get("note", "")))
    else:
        out.append("No document archive loaded - say "
                   "`read the documents in <folder>`.")
    nonzero = {k: v for k, v in (r.get("counts") or {}).items() if v}
    out.append("On record: %s."
               % (", ".join("%s %d" % kv for kv in sorted(nonzero.items()))
                  or "nothing yet"))
    out.append("Pending confirm: %s." % (r.get("pending") or "none"))
    return "\n".join(out)


def _render_b4(r, st):
    return r.get("reply") or r.get("note", "")


def _render_b5(r, st):
    if r.get("auto_web"):
        return ("**Web on miss: on**\n\nWhen routing and the decoder "
                "both find nothing, the question is looked up on the "
                "web as a last resort. Nothing is recorded, the page "
                "is cited, and the answer says it came from a lookup.")
    return ("**Web on miss: off**\n\nAn unmatched request stays a "
            "refusal - no network lookup happens unless you ask for "
            "one. The switch sits in the composer tool row.")


def _render_b6(r, st):
    pl = r.get("plan") or []
    base = "**One step needs you:** %s" % r.get("question", "")
    if pl:
        base += "\n\n" + "\n".join(pl)
    return base


def _render_b7(r, st):
    act = r.get("action")
    pl = r.get("plan") or []
    if act == "cancel":
        return "Plan cancelled - no further steps run."
    if act == "paused":
        return ("Plan paused - a step was left unconfirmed.\n\n"
                + "\n".join(pl) + "\n\nSay **continue** to pick it up.")
    if act == "complete":
        out = "All steps done:\n\n" + "\n".join(pl)
        # A step's answer is not a step status: a code step returns its
        # fenced block in `reply`, a document step returns the extract in
        # `value`, and listing only "done" would swallow the answer the
        # person asked for.
        said = [x.get("reply") or x.get("value")
                for x in (r.get("results") or [])
                if isinstance(x, dict) and (x.get("reply") or x.get("value"))]
        if said:
            out += "\n\n" + "\n\n".join(said)
        return out
    return ("Current plan:\n\n" + "\n".join(pl))


def _render_b8(r, st):
    nouns = ", ".join(r.get("nouns", {}).get("specific", [])) or "none yet"
    return ("Registered the **%s** tool - keywords: %s; record nouns: %s.\n"
            "Try: \"add the <thing> to my %s\"."
            % (r.get("tool"), ", ".join(r.get("keywords", [])),
               nouns, r.get("tool")))


def _render_b9(r, st):
    return ("Removed the **%s** tool from the registry. Its records and "
            "journal stay on disk (%s)."
            % (r.get("tool"), r.get("archive", "")))


def _render_b10(r, st):
    srcs = r.get("source")
    if isinstance(srcs, list) and srcs:
        return ("**Conflict on file:** %s\n\nSources: %s"
                % (r.get("value", ""), ", ".join("*%s*" % s for s in srcs)))
    if srcs:
        return "**Conflict on file:** %s *(source: %s)*" % (r.get("value", ""), srcs)
    return "**Conflict on file:** %s" % r.get("value", "")


def _code_source_note(r):
    """One honest line when code mode answered from the local copy."""
    if r.get("answer_source") == "local":
        return ("\n\n_Answered by rebar's local compatibility copy: no "
                "external rebar-code server is configured or available._")
    return ""


def _render_b11(r, st):
    if r.get("markdown"):
        return r["markdown"] + _code_source_note(r)
    lines = ["%s (%d lines)" % (r.get("file"), r.get("lines", 0))]
    if r.get("docstring"):
        lines.append('"%s"' % r["docstring"])
    if r.get("imports"):
        lines.append("imports: %s" % ", ".join(r["imports"]))
    for c in (r.get("classes") or [])[:8]:
        lines.append("class %s (line %d): %s"
                     % (c["name"], c["line"],
                        ", ".join(c["methods"]) or "no methods"))
    for f in (r.get("functions") or [])[:20]:
        lines.append("def %s(%d args) - %d lines from line %d"
                     % (f["name"], f["args"], f["span"], f["line"]))
    return "\n".join(lines) + _code_source_note(r)


def _render_b12(r, st):
    g = r.get("gate") or {}
    if r.get("smoke_only"):
        head = ("Test file %s written for %s from SIGNATURES alone - "
                "no test template in this codebase matches, so the "
                "whole file is primitive-annotation smoke tests."
                % (r.get("out"), r.get("target_stem")))
    else:
        head = ("Test file %s written for %s by copying the "
                "codebase's own test style (%s), subject %s -> %s."
                % (r.get("out"), r.get("target_stem"),
                   (r.get("template") or "?").split("/")[-1],
                   r.get("subject"), r.get("target_stem")))
    lines = [head]
    if r.get("smoke_added"):
        lines.append("Smoke tests appended for %d uncovered "
                     "function(s): %s - a smoke test's whole "
                     "assertion is 'it can be called'."
                     % (len(r["smoke_added"]),
                        ", ".join(r["smoke_added"])))
    if r.get("covered"):
        lines.append("Already referenced by existing tests (%d): %s."
                     % (len(r["covered"]), ", ".join(r["covered"])))
    if r.get("smoke_skipped"):
        lines.append("Not smoke-derivable (%d): %s."
                     % (len(r["smoke_skipped"]),
                        ", ".join("%s (%s)" % (s["fn"], s["reason"])
                                  for s in r["smoke_skipped"])))
    if not g.get("parses"):
        lines.append("GATE REFUSED: the generated file does not parse "
                     "- do not use it.")
    elif "rc" in g:
        lines.append("Gate (pytest on a materialized copy): %s passed, "
                     "%s failed, %s error(s)."
                     % (g.get("passed", 0), g.get("failed", 0),
                        g.get("errors", 0)))
    else:
        lines.append("Gate: %s" % (g.get("output") or "not run"))
    if not r.get("smoke_only"):
        lines.append("Copied and renamed, nothing invented: %d tokens "
                     "renamed (%s). The copied assertions are the "
                     "template's - adapt them to the target's real "
                     "behavior."
                     % (r.get("tokens_renamed", 0),
                        ", ".join("%s->%s" % kv
                                  for kv in (r.get("map") or
                                             {}).items())))
    return "\n".join(lines)


def _render_b13(r, st):
    g = r.get("gate") or {}
    lines = ["Assembled %s from %d templates (%s): %d blocks, %d "
             "lines, %d imports merged from %d."
             % (r.get("out"), len(r.get("sources") or []),
                " + ".join(r.get("sources") or []),
                r.get("blocks", 0), r.get("lines", 0),
                r.get("imports_emitted", 0),
                r.get("imports_in_sources", 0))]
    if not g.get("parses"):
        lines.append("GATE REFUSED: does not parse - do not use it.")
    else:
        pf = g.get("pyflakes")
        lines.append("Gate: parses%s."
                     % (", pyflakes clean" if g.get("clean")
                        else "; pyflakes: %s" % (pf or "na")))
    lines.append("Union of template blocks under one rename map (%d "
                 "tokens renamed) - byte-identical copies, nothing "
                 "invented; duplicate names are refused, not "
                 "shadowed."
                 % r.get("tokens_renamed", 0))
    return "\n".join(lines)


def _render_b14(r, st):
    sc = r.get("score") or {}
    steps = r.get("steps") or []
    lines = ["Plan '%s' compiled: %d/%d steps resolved "
             "(score %.2f), %d files, %d lines. Renames: %s%s"
             % (r.get("name"), sc.get("resolved", 0), sc.get("steps", 0),
                sc.get("fraction", 0.0), sc.get("files", 0),
                sc.get("lines", 0),
                ", ".join("%s->%s" % kv
                          for kv in (r.get("renames") or {}).items())
                or "none",
                " (strings included)" if r.get("everywhere") else "")]
    for s in steps:
        if s.get("status") == "done":
            info = s.get("info") or {}
            extra = ", ".join("%s %s" % (k, info[k])
                              for k in ("tokens_renamed", "lines",
                                        "blocks", "smoke_added",
                                        "flags", "binaries")
                              if k in info)
            lines.append("  done     %s -> %s%s"
                         % (s.get("line"),
                            ", ".join(s.get("files") or [])
                            or "(analysis only)",
                            " (%s)" % extra if extra else ""))
        else:
            lines.append("  UNRESOLVED %s -- %s"
                         % (s.get("line"), s.get("detail")))
    for c in r.get("conflicts") or []:
        lines.append("  CONFLICT %s already produced; the earlier "
                     "step wins -- %s"
                     % (c.get("file"), c.get("line")))
    for s in steps:
        if s.get("chained"):
            lines.append("  CHAINED %s consumed an earlier step's "
                         "artifact" % s.get("line"))
    fit = r.get("fit")
    if fit:
        lines.append("Fit vs issue: %d%% keyword coverage%s -- %s"
                     % (round(fit.get("coverage", 0) * 100),
                        " (FLAGGED)" if fit.get("flagged") else "",
                        ("MISSING: " + ", ".join(fit.get("missing")
                                                  or []))
                        if fit.get("missing")
                        else "all issue keywords present"))
    if r.get("scratch"):
        lines.append("Chained artifacts under %s (removed from the "
                     "archive after compilation)." % r["scratch"])
    lines.append("Note: " + r.get("note", ""))
    return "\n".join(lines)


def _render_b15(r, st):
    fl = r.get("flags") or []
    lines = ["Hunted %s against %s: %s (%d matched the target's "
             "identifiers, %d parsed), %d identifiers checked, "
             "%d with corpus evidence."
             % (r.get("target"), r.get("corpus"),
                ("%d of %d corpus python files walked"
                 % (r.get("corpus_walked", 0),
                    r.get("corpus_files", 0)))
                if r.get("corpus_walked") not in (
                        None, r.get("corpus_files"))
                else "%d corpus python files" % r.get("corpus_files", 0),
                r.get("scanned", 0),
                r.get("parsed", 0), len(r.get("idents") or []),
                len(r.get("evidence_idents") or []))]
    if not fl:
        lines.append("No flags - nothing contradicts the corpus "
                     "evidence (mixed corpora flag nothing).")
    for f in fl:
        if f.get("kind") == "guard":
            ev = f.get("example") or {}
            lines.append("FLAG %s:%d  %s"
                         % (r.get("target"), f.get("line"),
                            f.get("code")))
            lines.append(
                "     %s: %d corpus uses, %.0f%% inside '%s' - "
                "this one is '%s'. Corpus example: %s   (%s:%s)"
                % (f.get("ident"), f.get("corpus_total"),
                   100 * (f.get("pct") or 0), f.get("dominant"),
                   f.get("shape"), ev.get("code", ""),
                   ev.get("file", ""), ev.get("line", "")))
        else:
            lines.append("FLAG %s in %s  -  %s"
                         % (f.get("ident"), f.get("func"),
                            f.get("note", "")))
    conf = r.get("confirmed") or {}
    if conf:
        lines.append("Confirmed corpus-dominant shapes: %s."
                     % ", ".join("%s x%d" % kv
                                 for kv in sorted(conf.items())))
    if r.get("note"):
        lines.append("Note: %s" % r.get("note"))
    return "\n".join(lines)


def _render_b16(r, st):
    if r.get("ok"):
        return ("Tests: all green - %s passed (%s)."
                % (r.get("passed", 0), r.get("summary", "")))
    lines = ["Tests: %d passed, %d failed."
             % (r.get("passed", 0), r.get("failed", 0))]
    for f in (r.get("failures") or [])[:5]:
        lines.append("- %s: %s" % (f.get("test"), f.get("exception")))
        for fr in (f.get("frames") or [])[:6]:
            tag = []
            if fr.get("in_uncommitted_diff"):
                tag.append("line is in your UNCOMMITTED diff")
            if fr.get("last_commit"):
                tag.append("last touched by %s" % fr["last_commit"])
            lines.append("    %s:%d %s%s"
                          % (fr.get("file"), fr.get("line"),
                             fr.get("code") or "",
                             "  [%s]" % "; ".join(tag) if tag else ""))
    if not (r.get("failures") or []):
        lines.append("Summary: %s" % (r.get("summary") or ""))
    return "\n".join(lines)


def _render_b17(r, st):
    lines = ["Docstring coverage: %s%% (%d of %d public defs have "
             "docstrings; %d missing; %d source files scanned"
             "%s)."
             % (r.get("coverage_pct"), r.get("total_public", 0)
                - r.get("missing", 0), r.get("total_public", 0),
                r.get("missing", 0), r.get("scanned", 0),
                (", %d test files excluded"
                 % r["test_files_excluded"])
                if r.get("test_files_excluded") else "")]
    for f in (r.get("files") or [])[:10]:
        lines.append("- %s: %d/%d undocumented: %s"
                     % (f["path"].split("/")[-1], f["missing"],
                        f["total"], ", ".join(f["items"][:6])))
    return "\n".join(lines)


def _render_b18(r, st):
    if r.get("markdown"):
        return _review_markdown(r["markdown"], r) + _code_source_note(r)
    fs = r.get("findings") or []
    engines = ", ".join(sorted((r.get("counts") or {}).keys())) or \
        "the engines"
    if r.get("clean") or not fs:
        return ("%s %s (%s): clean - no findings from %s."
                % ("Security review of" if r.get("mode") == "security"
                   else "Reviewed", r.get("file"),
                   "%d files" % r.get("lines", 0)
                   if r.get("ext") == "tree"
                   else "%s lines" % r.get("lines", 0),
                   engines)) + _code_source_note(r)
    n = r.get("total_findings", len(fs))
    lines = ["%s %s (%s): %d finding%s%s."
             % ("Security review of" if r.get("mode") == "security"
                else "Reviewed", r.get("file"),
                "%d files" % r.get("lines", 0)
                if r.get("ext") == "tree"
                else "%s lines" % r.get("lines", 0),
                n, "" if n == 1 else "s",
                " (bandit rules)" if r.get("mode") == "security"
                else "")]
    if r.get("ext") == "tree":
        for fname, count in (r.get("counts") or {}).items():
            lines.append("- %s: %d finding%s"
                         % (fname, count, "" if count == 1 else "s"))
    for f in fs:
        loc = ("line %d" % f["line"]) if f.get("line") else "file-level"
        code = (" (%s)" % f["code"]) if f.get("code") else ""
        lines.append("- [%s] %s %s%s: %s"
                     % (_engine_label(f.get("engine")), f.get("file") or "",
                        loc, code,
                        f.get("message", "")))
    if r.get("engines_na"):
        lines.append("Not run (unavailable): %s."
                     % ", ".join(_engine_label(e)
                                 for e in r["engines_na"]))
    if r.get("skipped"):
        lines.append("Static analysis read %d of %d files within its time "
                     "budget." % (r.get("scanned", 0),
                                  r.get("scanned", 0) + r["skipped"]))
    if r.get("total_findings", len(fs)) > len(fs):
        lines.append("(showing %d of %d)" % (len(fs),
                                              r["total_findings"]))
    return "\n".join(lines) + _code_source_note(r)


#: The external rebar-code review states its head with the path in backticks
#: and its unavailable engines by their internal function names. Both are
#: facts about its implementation, not about the review, and a reader of the
#: answer should see the same words the local renderer uses.
_EXT_REVIEW_HEAD = re.compile(r"^`([^`]+)`:\s*(.*)$")
_EXT_REVIEW_NA = re.compile(
    r"Not available on this machine:\s*([^.\n]+)\.", re.M)


def _review_markdown(md, r):
    """The external review Markdown, worded like a rebar review.

    The body - the finding table, every line and message - is kept exactly as
    the server wrote it; only the head and the unavailable-engine line are
    normalized, so the answer still shows the external result rather than a
    re-rendering of part of it.
    """
    text = str(md or "")
    lines = text.splitlines()
    if lines:
        m = _EXT_REVIEW_HEAD.match(lines[0])
        if m:
            lines[0] = "Reviewed %s: %s" % (m.group(1), m.group(2))
            text = "\n".join(lines)
    if "Reviewed " not in text:
        subject = r.get("file")
        if subject:
            text = "Reviewed %s.\n\n%s" % (subject, text)

    def _na(m):
        names = re.findall(r"`([^`]+)`", m.group(1))
        return "Not run (unavailable): %s." % ", ".join(
            _engine_label(n) for n in names)

    return _EXT_REVIEW_NA.sub(_na, text)


def _render_b19(r, st):
    if r.get("markdown"):
        return r["markdown"] + _code_source_note(r)
    ren = ", ".join("%s->%s" % kv for kv in r.get("renames", {}).items())
    prov = ("%d lines from %s; %d identifier tokens renamed (%s) across "
            "%d lines%s; the rest is a byte-identical copy. Every byte is "
            "copied or substituted - nothing is generated."
            % (r.get("lines", 0), r.get("template", ""),
               r.get("tokens_renamed", 0), ren or "file name only",
               r.get("changed_lines", 0),
               "; strings included in the substitution"
               if r.get("strings") else ""))
    s = r.get("summary") or {}
    head = "Generated %s from %s." % (r.get("new_name"), r.get("template"))
    if s.get("docstring"):
        head += " It is %r." % s["docstring"]
    if s.get("defs"):
        head += " Structure: %s." % "; ".join(s["defs"][:8])
    if r.get("text_mode"):
        head += (" Text template: identifier-boundary renaming only - "
                 "no structure is parsed or understood; the body "
                 "logic is the template's, renamed.")
    else:
        head += (" The structure is understood (names, signatures), not "
                 "the meaning - the body logic is the template's, renamed.")
    v = r.get("verify") or {}
    if v.get("undefined") is False:
        prov += (" Gate FLAGGED: %s"
                 % "; ".join((v.get("errors") or ["undefined names"])[:2]))
    elif v.get("undefined") is True:
        prov += " Gate: undefined names clean (pyflakes)."
    if r.get("text_mode"):
        prov += (" Syntax check: %s."
                 % ("bash -n ok" if r.get("validated") is True
                    else "n/a (no parser for this kind)"))
        bh = r.get("behavior") or {}
        if bh.get("verified") is True:
            prov += (" Behavior: verified equal to the template on a "
                     "sample input.")
        elif bh.get("verified") is False:
            prov += " Behavior: DIFFERS from the template."
        elif bh:
            prov += (" Behavior: not verified (%s)."
                     % (bh.get("note") or "no sample run"))
        prov += (" Text template: identifier-boundary renaming, "
                 "strings included.")
    for warn in r.get("warnings") or []:
        prov += " MEASURED HAZARD - %s" % warn
    fence = r.get("lang") if r.get("text_mode") else "python"
    return "%s\n\n```%s\n%s\n```\n\n%s" % (
        head, fence, r.get("code", ""), prov) + _code_source_note(r)


def _render_b20(r, st):
    if r.get("markdown"):
        return r["markdown"] + _code_source_note(r)
    fs = r.get("files") or []
    rows = []
    for x in fs:
        mark = {True: "ok", False: "FAILED", None: "n/a"}[x.get("validated")]
        rows.append("  %-52s %5d lines  %-7s %s" % (
            x.get("out", ""), x.get("lines", 0), mark,
            ("%d renamed" % x["renamed"]) if x.get("renamed") else "copy"))
    ren = ", ".join("%s->%s" % kv
                    for kv in (r.get("renames") or {}).items()) or "file names only"
    head = ("Boilerplated %d files (%d lines) as '%s' from %s:\n%s\n\n"
            "Renames: %s%s. %d tokens renamed in total. Validation: "
            "%d parse ok, %d FAILED, %d not checkable here.%s\n"
            "Every byte is copied or substituted - nothing is generated. "
            "Bodies keep the templates' logic, renamed; the full file "
            "contents ride along in the response for extraction"
            "%s."
            % (len(fs), r.get("total_lines", 0), r.get("new_name"),
               r.get("source"), "\n".join(rows), ren,
               " (strings included)" if r.get("strings") else "",
               r.get("tokens_renamed", 0), r.get("validated_ok", 0),
               r.get("validated_bad", 0),
               len(fs) - (r.get("validated_ok", 0)
                          + r.get("validated_bad", 0)),
               (" Skipped %d non-text files: %s."
                % (len(r["skipped"]), ", ".join(r["skipped"][:5])))
               if r.get("skipped") else "",
               ("; %d binary assets byte-identical (base64)"
                % r["binaries"]) if r.get("binaries") else ""))
    for warn in r.get("warnings") or []:
        head += "\nMEASURED HAZARD - %s" % warn
    if r.get("validated_bad"):
        head = "WARNING: %d files failed validation.\n\n" % \
            r["validated_bad"] + head
    g = r.get("gate") or {}
    if g and not g.get("error"):
        bits = []
        if g.get("undefined_bad"):
            bits.append("undefined names FLAGGED in %d files"
                        % g["undefined_bad"])
        elif g.get("undefined_ok"):
            bits.append("undefined names clean (%d files)"
                        % g["undefined_ok"])
        for k, lbl in (("import_smoke", "import smoke"),
                       ("entry", "entry import")):
            if g.get(k) is True:
                bits.append("%s ok" % lbl)
            elif g.get(k) is False:
                bits.append("%s FAILED" % lbl)
        if bits:
            head += "\nGate: %s." % "; ".join(bits)
        for e in (g.get("errors") or [])[:3]:
            head += "\n  gate says: %s" % e
        t = g.get("tests")
        if isinstance(t, dict):
            head += "\nTests (L5): %s%s" % (
                "passed" if t.get("ok") else "FAILED",
                (" - %s" % t["summary"]) if t.get("summary") else "")
            if t.get("excerpt"):
                head += "\n  first failure: %s" % t["excerpt"]
    ceg = r.get("cegis")
    if ceg:
        head += ("\nCEGIS repair: dropped %s after the gate named "
                 "them; %d pass(es)%s."
                 % (", ".join(d["segment"] for d in ceg["dropped"]),
                    ceg["passes"],
                    " - gate now clean" if ceg.get("terminated_clean")
                    else " - gate still flagged"))
    return head + _code_source_note(r)


def _render_b21(r, st):
    return r.get("question", "") + " " + r.get("note", "")


_CONFIRM_HEADS = {
    "create": ("I'm ready to record this", "Here's what I'll save",
               "Ready to save this"),
    "edit": ("I'm ready to update this", "Here's the change I'll make",
             "Ready to update this"),
    "delete": ("I'm ready to remove this", "This will delete the record",
               "Ready to remove this"),
}
_CONFIRM_HEADS_GENERIC = (
    "Needs your confirmation",
    "Can you confirm this?",
    "One thing before I go ahead",
)
_CONFIRM_REPLIES = (
    "Reply **confirm** to go ahead, or **decline** to cancel.",
    "Say **confirm** to do it, or **decline** to leave it.",
    "**Confirm** to proceed - **decline** to back out.",
)


def _render_b22(r, st):
    note = r.get("note", "")
    action = r.get("action", "")
    head = _voice(r, "confirm.head.%s" % (action or "other"),
                  _CONFIRM_HEADS.get(action) or _CONFIRM_HEADS_GENERIC)
    # A destructive confirmation has to name what it would destroy. The
    # fallback used to be the tool, which produced "I'm ready to remove
    # this: procedures" and asked a person to approve an action against a
    # whole archive. The record is the subject; the tool is only where it
    # lives, and saying where matters most for a delete.
    rec = r.get("record") or {}
    named = str(rec.get("item") or rec.get("title") or "").strip()
    if named:
        named = named[:1].upper() + named[1:]
    if note:
        body = note
    elif named and action == "delete":
        body = "%s (in %s)" % (named, r.get("tool", ""))
    elif named:
        body = named
    else:
        body = r.get("tool", "")
    if body and not body.endswith((".", "!", "?")):
        body += "."
    out = ("**%s:** %s\n\n%s"
           % (head, body, _voice(r, "confirm.reply", _CONFIRM_REPLIES)))
    if r.get("plan"):
        out += ("\n\n*Plan progress (step %d of %d):*\n%s"
                % (r.get("plan_step", 0), len(r["plan"]),
                   "\n".join(r["plan"])))
    return out


# Developer vocabulary that may ride on a refusal's detail. It belongs to the
# trace, which the person can open, not to the sentence they read first.
_INTERNAL_DETAIL = ("contract:", "no compatible", "no_tool", "family_rejected",
                    "fallback", "doorman", "intent decoder", "verdict",
                    "trace", "replay", "unknown question type",
                    "no document retrieved")

_ACTION_WORD = {"create": "add", "query": "list or total",
                "edit": "edit", "delete": "remove"}


def _customer_detail(det):
    """A detail safe to show a person: short prose, no pipeline vocabulary."""
    d = str(det or "").strip()
    if not d:
        return ""
    # The external rebar-code server's own error is not pipeline
    # vocabulary: it is the one clue a person can act on or report. The
    # client bounds it (ring buffer, capped line, optional spill file), so
    # it is shown as the server wrote it.
    if d.startswith("rebar-code server:"):
        return d
    low = d.lower()
    if any(m in low for m in _INTERNAL_DETAIL):
        return ""
    return d


def _supported_verbs(actions):
    if isinstance(actions, str):
        actions = [a.strip() for a in actions.split(",") if a.strip()]
    words = []
    for a in actions or []:
        w = _ACTION_WORD.get(str(a))
        if w and w not in words:
            words.append(w)
    return ", ".join(words)


def _singular(name):
    n = str(name or "")
    return n[:-1] if n.endswith("s") and not n.endswith("ss") else n


def _a(name):
    n = str(name or "")
    return ("an " if n[:1].lower() in "aeiou" else "a ") + n


def _refusal_case(r):
    """What kind of dead end this is, from fields the engine already produced.

    A tool that resolved but could not act is a different answer from a tool
    that resolved and found no record, and both differ from words that named
    nothing at all. The classification never invents a subject: the tool name
    is the one the pipeline resolved, and the ask is the text it received.
    """
    reason = str(r.get("reason") or "")
    tool = r.get("tool")
    ask = str(r.get("ask") or "").strip()
    if isinstance(tool, str) and tool:
        if reason in ("nonexistent", "no_record", "no_subject"):
            return {"kind": "no_record", "subject": tool}
        if reason in ("no_action", "no_tool"):
            return {"kind": "unsupported_action", "subject": tool}
        return {}
    if reason == "no_tool":
        low = ask.lower()
        personal = bool(re.search(
            r"\b(?:my|our|i|me|we|mine|ours)\b", low))
        question = ask.endswith("?") or bool(re.match(
            r"^(?:who|what|when|where|which|why|how|whose)\b", low))
        if question and not personal:
            return {"kind": "off_domain"}
        return {"kind": "unknown_subject", "subject": ask}
    return {}


# --- refusal voices -------------------------------------------------------
# A refusal is a dead end only when it sounds like one. Every variant of a
# reason makes the same claim - what is missing and what was not done - and
# the specific exit line under it is chosen the same way. The classification
# still comes from _refusal_case: nothing here invents a subject.
_REFUSAL_LEADS = {
    "nonexistent": (
        "I have nothing on record for that.",
        "Nothing on file matches that.",
        "I don't have anything on record for that one.",
    ),
    "no_record": (
        "I don't have that on record - nothing you have told me covers it, "
        "so I won't guess or look it up on the web.",
        "That one isn't on record: nothing you have told me covers it, so I "
        "won't guess or search the web for it.",
        "Nothing you have told me covers that, so I won't guess or look it "
        "up online.",
    ),
    "ambiguous": (
        "That is ambiguous on file - several entries match, so I won't guess.",
        "More than one entry matches that - I won't pick one for you.",
        "That could be more than one record, so I didn't guess.",
    ),
    "no_tool": (
        "I can't do that one here.",
        "That one isn't something I can do here.",
        "I don't have a way to do that here.",
    ),
    "tool_ambiguous": (
        "That request could route to more than one tool - can you be more "
        "specific?",
        "More than one tool could take that - which did you mean?",
        "I can read that two ways - say a little more?",
    ),
    "no_subject": (
        "I couldn't tell what this is about, so I did nothing.",
        "I lost the subject of that one - nothing was done.",
        "I couldn't tell what to act on, so nothing happened.",
    ),
    "no_value": (
        "I couldn't tell what to record, so I did nothing.",
        "Nothing to record yet - say what the value is.",
        "I need the value too, so nothing was saved.",
    ),
    "secret_refused": (
        "I don't store secrets - nothing was recorded.",
        "I don't store secrets, so nothing was saved.",
        "I don't store secrets - that one stays out of the archive.",
    ),
    "nothing_pending": (
        "There is nothing waiting for confirmation.",
        "Nothing is pending right now.",
        "You have nothing to confirm.",
    ),
    "no_field": (
        "I don't hold what that question needs, so I didn't guess.",
        "That field isn't on file, so I didn't guess.",
        "I don't have the field that question needs - no guess from me.",
    ),
    "comparison": (
        "That asks for two numbers at once, so I didn't guess.",
        "That is two figures at once - I didn't want to invent one.",
        "I can't answer that as a single number, so I didn't guess.",
    ),
    "no_stock": (
        "I don't track what you have on hand, so I didn't answer from "
        "something else.",
        "I don't keep stock counts, so I won't answer that from the nearest "
        "list.",
        "What you have on hand isn't something I track - I didn't answer "
        "from something else.",
    ),
}
_OFF_DOMAIN = (
    "That isn't something I do - I work with your own records (meetings, "
    "expenses, books, lists, documents), not the world in general.",
    "I'm not a general search engine - I work with your own records: "
    "meetings, expenses, books, lists and documents.",
    "That is outside what I handle - I answer from your own records, not "
    "from the world at large.",
)
_OFF_DOMAIN_NEXT = (
    "If you want it looked up online, say **web** and I'll search for it.",
    "Say **web** if you want me to search online for it.",
    "I can look it up online if you say **web**.",
)
_UNSUPPORTED_ACTION = (
    "I know **%s**, but I can't do that with it.",
    "**%s** is on file, though that isn't an action it supports.",
    "I have **%s**, but not for that.",
)
_UNSUPPORTED_NEXT = (
    "Name one of those verbs - for example 'add %s' - and I'll do it.",
    "Try one of those - 'add %s', say - and I'll take it from there.",
    "Pick one of those verbs and I'll run it: 'add %s' works.",
)
_NO_RECORD = (
    "I don't have that on record - nothing filed under that name covers it.",
    "Nothing on file under that name, so I have nothing to answer with.",
    "That one isn't on record - I found nothing filed under that name.",
)
_NO_RECORD_SUBJECT = (
    "I don't have that on record - nothing in **%s** covers it.",
    "Nothing on file in **%s**, so I won't guess.",
    "I couldn't find anything in **%s**.",
)
_NO_RECORD_NEXT = (
    "Tell me the name it's filed under, or add it first: 'add %s'.",
    "If it goes by another name, say that - or add it first: 'add %s'.",
    "Name it as it's filed, or add it: 'add %s'.",
)
_UNKNOWN_SUBJECT = (
    "I don't know what '%s' refers to, and nothing on file matches it.",
    "'%s' doesn't match anything I have - I can't tell what it refers to.",
    "I couldn't place '%s', and nothing on file matches it.",
)
_UNKNOWN = (
    "I don't know what that refers to, and nothing on file matches it.",
    "I couldn't tell what that refers to, and nothing on file matches it.",
)
_UNKNOWN_NEXT = (
    "Rephrase it - name the record you mean, or say what you want me to do "
    "with it.",
    "Say it another way - which record, and what should I do with it?",
    "Name the record you mean, or tell me what to do with it.",
)


def _render_b23(r, st):
    reason = str(r.get("reason") or "")
    case = _refusal_case(r)
    kind = case.get("kind")
    subject = str(case.get("subject") or "").strip()
    nxt = ""
    if kind == "off_domain":
        base = _voice(r, "refusal.off_domain", _OFF_DOMAIN)
        nxt = _voice(r, "refusal.off_domain_next", _OFF_DOMAIN_NEXT)
    elif kind == "unsupported_action":
        verbs = (_supported_verbs(case.get("verbs")
                                  or case.get("actions"))
                 or "add, list or total, edit, remove")
        base = _voice(r, "refusal.unsupported", _UNSUPPORTED_ACTION) % subject
        if verbs:
            base += " What I can do with %s: %s." % (subject, verbs)
        nxt = _voice(r, "refusal.unsupported_next", _UNSUPPORTED_NEXT) \
            % _a(_singular(subject))
    elif kind == "no_record":
        if subject:
            base = _voice(r, "refusal.no_record_subject",
                          _NO_RECORD_SUBJECT) % subject
        else:
            base = _voice(r, "refusal.no_record", _NO_RECORD)
        nxt = _voice(r, "refusal.no_record_next", _NO_RECORD_NEXT) \
            % _a(_singular(subject or "record"))
    elif kind == "unknown_subject":
        if subject:
            phr = subject if len(subject) <= 70 else subject[:67] + "..."
            base = _voice(r, "refusal.unknown_subject",
                          _UNKNOWN_SUBJECT) % phr
        else:
            base = _voice(r, "refusal.unknown", _UNKNOWN)
        nxt = _voice(r, "refusal.unknown_next", _UNKNOWN_NEXT)
    elif reason == "ambiguous" and r.get("question"):
        # the engine already built the concrete disambiguation ask
        # ("Which one do you mean: X (date); Y (date)?") - surfacing it
        # beats the generic "several entries match" wording, which
        # lies when only one record is on file
        base = r["question"]
    else:
        base = _voice(r, "refusal.%s" % (reason or "unknown"),
                      _REFUSAL_LEADS.get(reason)
                      or _REFUSAL_LEADS["no_tool"])
    det = _customer_detail(r.get("detail"))
    out = "%s%s" % (base, "\n\n*(%s)*" % det if det else "")
    note = (r.get("advice") or "").strip()
    if note and note not in out and not nxt:
        # a refusal that says what would work is the difference between a
        # dead end and a rephrase, and the engine already wrote the exit.
        # Only advice, never a detail note: "closest: dentist" is noise to
        # someone who asked about their office wifi.
        out += "\n\n%s" % note
    if nxt:
        out += "\n\n%s" % nxt
    return out


_WEB_HEADS = (
    "**Web lookup - %s:**",
    "**From the web - %s:**",
    "**Online answer - %s:**",
)
_WEB_RESORT_HEADS = (
    "**Web answer, last resort - %s:**",
    "**Nothing local matched, so I looked online - %s:**",
    "**Web answer (last resort) - %s:**",
)
_WEB_NOTES = (
    "Fetched live from the web; nothing was recorded.",
    "That came from a live lookup; nothing was saved.",
    "Live web result - nothing was recorded.",
)


def _render_b24(r, st):
    body = _tidy_fragment(r.get("value", ""))
    if r.get("summary"):
        body = "%s\n\n**Sources**\n%s" % (r["summary"],
                                          r.get("sources") or "")
    if r.get("resort"):
        head = _voice(r, "web.resort_head", _WEB_RESORT_HEADS)
    else:
        head = _voice(r, "web.head", _WEB_HEADS)
    note = _voice(r, "web.note", _WEB_NOTES)
    return "%s\n\n%s\n\n*%s*" % (head % r.get("query", "?"), body, note)

def _render_pr(r, st):
    act = r.get("action")
    if act == "diff":
        t = r.get("totals") or {}
        fl = r.get("files") or []
        lines = ["Changed vs %s: %d files (+%d/-%d)."
                 % (r.get("base"), t.get("files", 0),
                    t.get("plus", 0), t.get("minus", 0))]
        if not fl:
            lines.append("The working tree is clean vs %s - "
                         "nothing to summarize." % r.get("base"))
        for f in fl[:12]:
            kind = {"A": "new", "M": "modified",
                    "D": "deleted"}[f.get("status", "M")]
            bit = "- %s (%s, +%d/-%d)" % (f.get("path"), kind,
                                          f.get("plus", 0),
                                          f.get("minus", 0))
            fu = f.get("functions") or {}
            tags = []
            if fu.get("added"):
                tags.append("functions added: "
                            + ", ".join(fu["added"][:6]))
            if fu.get("changed"):
                tags.append("functions changed: "
                            + ", ".join(fu["changed"][:6]))
            if fu.get("removed"):
                tags.append("functions removed: "
                            + ", ".join(fu["removed"][:6]))
            if tags:
                bit += " - " + "; ".join(tags)
            lines.append(bit)
        if len(fl) > 12:
            lines.append("(%d more files)" % (len(fl) - 12))
        return "\n".join(lines)
    if act == "review":
        fs = r.get("findings") or []
        head = ("Diff review vs %s: %d changed, %d deleted file(s)."
                % (r.get("base"), r.get("changed_files", 0),
                   r.get("deleted_files", 0)))
        if r.get("clean") or not fs:
            return head + "\nNo new findings on changed lines."
        lines = [head + " %d findings on changed lines."
                 % r.get("total_findings", len(fs))]
        for f in fs:
            loc = ("line %d" % f["line"]) if f.get("line") else "file-level"
            code = (" (%s)" % f["code"]) if f.get("code") else ""
            lines.append("- [%s] %s %s%s: %s"
                         % (_engine_label(f.get("engine")),
                            f.get("file") or "", loc,
                            code, f.get("message", "")))
        if r.get("engines_na"):
            lines.append("Not run (unavailable): %s."
                         % ", ".join(_engine_label(e)
                                     for e in r["engines_na"]))
        return "\n".join(lines)
    if act == "triage":
        fl = r.get("files") or []
        lines = ["Triage over %d python files - top %d by "
                 "deterministic risk (engine findings and structure "
                 "only; scores are explainable weights, not model "
                 "opinions):" % (r.get("scanned", 0), len(fl))]
        if r.get("ruff_na"):
            lines.append("ruff unavailable - structure facts only.")
        for f in fl:
            bd = f.get("breakdown") or {}
            lines.append("- %s (risk %d): ruff %d, structure %d, "
                         "%d lines"
                         % (f["path"], f.get("score", 0),
                            bd.get("ruff", 0), bd.get("structure", 0),
                            bd.get("loc", 0)))
            for m in (f.get("top") or [])[:3]:
                lines.append("    - %s" % m)
        if not fl:
            lines.append("No python files flagged - nothing with "
                         "findings or structure risk.")
        return "\n".join(lines)
    if act == "todos":
        items = r.get("items") or []
        lines = ["TODO inventory: %d items in %s."
                 % (r.get("total", 0), r.get("repo", ""))]
        for it in items[:15]:
            lines.append("- %s:%d %s: %s"
                         % (it.get("file"), it.get("line", 0),
                            it.get("tag"), it.get("text", "")))
        if len(items) > 15:
            lines.append("(%d more)" % (len(items) - 15))
        if r.get("capped"):
            lines.append("(scan capped)")
        return "\n".join(lines)


def _render_docs(r, st):
    act = r.get("action")
    if act == "ingest":
        sk = r.get("skipped") or []
        files, source = r.get("files", 0), r.get("source", "")
        if r.get("documents_only"):
            # a repo-wide read must always state its scope - the bare
            # "Read and ready." variant would hide what was indexed
            base = ("Read and ready - %d document files indexed from %s."
                    % (files, source))
        else:
            # same facts, different words; the choice is seeded by the turn,
            # not drawn at random, so a repeated read reads the same and two
            # different reads do not echo each other
            base = _voice(r, "docs.ingest", (
                "Read and ready - %d files from %s are indexed."
                % (files, source),
                "Read and ready - %d files indexed from %s." % (files, source),
                "Read and ready. %d files from %s are in." % (files, source),
                "Done - %d files read and indexed from %s, ready when you "
                "are." % (files, source),
            ))
        if sk:
            base += " Skipped %d unreadable: %s" % (
                len(sk), ", ".join(s["file"] for s in sk[:5]))
        if r.get("documents_only"):
            base += (" (documents only - the folder holds 100+ document"
                     " files, so code was left out)")
        if r.get("note"):
            base += ". %s" % r["note"]
        return base
    if act == "save":
        files = ", ".join("`%s`" % f for f in (r.get("files") or [])[:5])
        folder = r.get("folder", "documents")
        return _voice(r, "docs.save", (
            "Saved with the **%s** - %s. It is searchable now."
            % (folder, files),
            "Filed under **%s**: %s. Searchable from here." % (folder, files),
            "Got it - %s saved in **%s**, searchable now." % (files, folder),
        ))
    if act == "receive":
        files = ", ".join("`%s`" % f for f in (r.get("files") or [])[:5])
        note = r.get("note", "")
        return _voice(r, "docs.receive", (
            "Filed %s to the searchable inbox. %s" % (files, note),
            "Received %s - it is in the searchable inbox. %s" % (files, note),
            "%s is filed to the inbox and searchable. %s" % (files, note),
        )).rstrip()
    if act == "query":
        src = r.get("source")
        v = _tidy_fragment(r.get("value", ""))
        if v.startswith("**") or "\n" in v:
            # markdown whatis answer: title, meta line, bullets - the
            # sources are cited inside, a trailing "(source: X)" would
            # land after the ask-back line and read as noise
            return v
        if isinstance(src, str) and " > " in src and v and \
                src.split(" > ")[0] == v:
            # the answer IS the file, so citing the file again says
            # nothing; the half of the citation worth reading is where in
            # the document it was read
            return "%s (read from %s)" % (
                v, " > ".join(src.split(" > ")[1:]))
        # a source the answer already names is not repeated: the citation is
        # part of the text exactly when the question asked for it
        leaf = os.path.basename(str(src)) if isinstance(src, str) else ""
        tail = (" (source: %s)" % src) if src and not (leaf and leaf in v) else ""
        return "%s%s" % (v, tail)
    if act == "forget":
        mem = r.get("memory") or {}
        gone = mem.get("forgotten")
        name = r.get("document")
        if name:
            # one file: the answer names it, because "cleared" over an
            # archive of many documents does not tell the owner which one
            if gone:
                return ("%s is forgotten, and %d remembered section%s went "
                        "with it."
                        % (name, gone, "" if gone == 1 else "s"))
            if mem.get("reason") == "off":
                return ("%s is forgotten. Memory is switched off in this "
                        "deployment, so nothing was removed from it." % name)
            return "%s is forgotten. Nothing was remembered from it." % name
        if gone:
            return ("Document archive cleared, and %d remembered "
                    "section%s went with it."
                    % (gone, "" if gone == 1 else "s"))
        if mem.get("reason") == "off":
            # a zero over a store nobody consulted would read as an empty
            # memory rather than as a missing one
            return ("Document archive cleared. Memory is switched off in "
                    "this deployment, so nothing was removed from it.")
        return "Document archive cleared. Nothing was remembered from it."
    if act == "diagram":
        src = r.get("source")
        note = _voice(r, "docs.diagram", (
            "A grounded outline of **%s** from *%s* - each point is a "
            "sentence of the archived text, nothing invented.",
            "Here is **%s** as an outline from *%s* - every point a sentence "
            "of the archived text, nothing invented.",
            "**%s**, outlined from *%s*: each point is a sentence of the "
            "archive, nothing added.",
        )) % (r.get("subject", ""), src or "the archive")
        return "```mermaid\n%s\n```\n\n%s" % (r.get("value", ""), note)


def _render_parts(r):
    """A compound turn's answer: every part it did, each under its own rules.

    The aggregate's lead record used to be the whole reply, so "add honey ...
    and schedule a meeting ..." answered only about the honey even when the
    meeting had landed. A part that needs the person keeps its own confirm or
    refusal sentence. Returns None when the turn is not compound.
    """
    parts = [p for p in (r.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 2:
        return None
    said = []
    for part in parts:
        pst = part.get("status")
        if pst == "pending_confirm":
            txt = _render_b22(part, pst)
        elif pst == "abstain":
            txt = _render_b23(part, pst)
        else:
            txt = _render_done(part, pst)
        if txt:
            said.append(txt)
    if not said:
        return None
    return "\n".join("- " + s.replace("\n", "\n  ") for s in said)


# --- record answer leads --------------------------------------------------
# One palette per answer shape. Every entry carries the same fact slots and
# the same figures; only the frame around them changes, so a variant can
# never add, drop or round a number, and the table underneath is untouched.
_SUM_LEADS = (
    "The total is **%s** across %d matching record%s",
    "That comes to **%s** across %d matching record%s",
    "**%s** in total across %d matching record%s",
    "All of that comes to **%s** over %d matching record%s",
)
_COUNT_LEADS = (
    "You have %d record%s matching that",
    "That is %d matching record%s",
    "I found %d matching record%s",
    "%d matching record%s on file",
)
_AVERAGE_LEADS = (
    "**Average: %s** across %d matching record%s (total %s)",
    "The average is **%s** across %d matching record%s - %s in total",
    "On average, **%s** over %d matching record%s (%s total)",
)
_GROUP_HEADS = (
    "**By %s:**",
    "**Split by %s:**",
    "**Breakdown by %s:**",
)
_COMPARE_HEADS = (
    "**%s vs %s**",
    "**%s compared with %s**",
    "**%s against %s**",
)
_EXTREME_HEADS = (
    "**%s: %s** among %d matching record%s",
    "**%s: %s** out of %d matching record%s",
    "**%s: %s** - the pick of %d matching record%s",
)
_PAST_LEADS = ("Before", "Earlier", "It changed")
_EMPTY_SUM = (
    "The total is **0** - no matching records.",
    "No matching records, so the total is **0**.",
    "Nothing matches, so that total is **0**.",
)
_EMPTY_COUNT = (
    "You have 0 matching records.",
    "No matching records.",
    "Nothing matches that yet.",
)
_CREATE_FACT = (
    "Saved: your %s is %s%s.",
    "Got it - your %s is %s%s.",
    "Noted: your %s is %s%s.",
    "Your %s is now %s%s.",
)
_CREATE_FACT_NAMED = (
    "Saved: %s is %s%s.",
    "Got it - %s is %s%s.",
    "Noted: %s is %s%s.",
)
_CREATE_KV = (
    "Saved: %s",
    "On record: %s",
    "Done - %s",
)
_CREATE_MANY = (
    "Saved %d item%s. %s%s",
    "%d item%s saved. %s%s",
    "All %d item%s are in. %s%s",
)
_DUPLICATE_LEADS = (
    "Already saved: %s Nothing was added twice.",
    "That was already on record: %s Nothing was added twice.",
    "I had that one already - %s Nothing was added twice.",
)
_EDIT_VALUE = (
    "Updated: your %s is now %s.",
    "Updated - your %s is now %s.",
    "Your %s is now %s.",
)
_DELETE_VALUE = (
    "Removed: your %s was %s.",
    "Removed - your %s was %s.",
    "Gone: your %s, which was %s.",
)
_EDIT_REC = (
    "Updated: %s",
    "Updated - %s",
    "Done: %s",
)
_DELETE_REC = (
    "Removed: %s",
    "Removed - %s",
    "Gone: %s",
)
_MARK_REC = (
    "Marked: %s",
    "Marked - %s",
    "Done: %s",
)


def _render_done(r, st):
    if r.get("on_hand_reply"):
        return r["on_hand_reply"]
    if r.get("action") == "session_context":
        # a recap is prose the organ already wrote; the envelope around it is
        # for callers. Rendering the dict here put raw JSON in the chat, while
        # the HTTP surface special-cased the same answer back to its reply -
        # two surfaces, two answers, one of them unreadable.
        return r.get("reply") or "no earlier turns in this session yet"
    if r.get("tool") == "currency":
        # a conversion is one short prose answer (table lines and rates);
        # the envelope's structured fields are for callers, not the chat
        return r.get("value") or "I can't convert that."
    if r.get("tool") == "calculator":
        # one line: the expression as read, then its value
        return r.get("value") or "I can't calculate that."
    if r.get("tool") == "databases":
        # A database answer is prose plus evidence, never the result dict:
        # the generic json.dumps fallback used to leak the whole envelope.
        answer = r.get("answer") or r.get("value")
        if isinstance(answer, str) and answer.strip():
            note = r.get("note")
            return answer + (("\n%s" % note) if note else "")
    out = None
    act = r.get("action")
    if act == "query":
        recs = r.get("records", [])
        past = r.get("past") or []
        if past:
            # the question was about the past, so the past is the answer.
            # Printing today's value with the history underneath answers a
            # different question than the one asked.
            said = []
            for p in past[:3]:
                since = _since({"stated_since": p.get("since")}).strip()
                said.append("your %s was %s%s; it is %s now."
                            % (p.get("title", "?"), p.get("was", ""),
                               (" (%s)" % since) if since else "",
                               p.get("now", "")))
            return _voice(r, "records.past", _PAST_LEADS) + ": " \
                + " ".join(said)
        if not recs:
            # an aggregate over no rows is still an answer (a count of 0, a
            # total of 0), not a missing memory; only the plain list query
            # falls back to "nothing on record"
            agg = r.get("aggregate")
            if agg == "count":
                return _voice(r, "records.empty_count", _EMPTY_COUNT)
            if agg == "sum":
                return _voice(r, "records.empty_sum", _EMPTY_SUM)
            if agg == "average":
                return "**No matching records, so there is no average.**"
            if agg == "group":
                return "**By %s:**\nno records" % r.get("groupBy", "value")
            return "I have nothing on record for that."
        if r.get("tool") in ("contacts", "meetings"):
            deduped = []
            seen_content = set()
            for rec in recs:
                key = tuple(sorted(
                    (k, str(v)) for k, v in rec.items()
                    if k not in ("id", "valid_from", "stated_since")))
                if key in seen_content:
                    continue
                seen_content.add(key)
                deduped.append(rec)
            recs = deduped
        # identical rows collapse to one line with a count. Fifteen records
        # that print the same thing are one fact repeated, and a wall of
        # repeats reads as a bug while hiding the number that matters. The
        # count keeps the information; only the repetition goes.
        lines = []
        rows = []
        seen = {}
        for rec in recs:
            rec = _record_view(r.get("tool"), rec)
            if "value" in rec:  # facts: "Your topic is: value (since date)."
                topic = str(rec.get("title", "?"))
                if topic[1:] == topic[1:].lower():
                    topic = topic[:1].lower() + topic[1:]
                since = _since(rec)
                line = "Your %s is %s%s." % (
                    topic, _value_text(rec["value"]),
                    (" (%s)" % since.strip()) if since else "")
            else:
                line = _kv_md(rec)
            seen.setdefault(line, []).append(rec)
            if len(seen[line]) == 1:
                lines.append(line)
                rows.append((rec, line))
        out = [("%s *(x%d)*" % (ln, len(seen[ln])))
               if len(seen[ln]) > 1 else ln for ln in lines]
        # the header says which arithmetic answered the question, so a
        # count question gets a count, a spending question gets a total, a
        # grouping question gets a breakdown and an extreme question gets
        # the cheapest or the dearest row. None of it is invented here:
        # every figure was computed over exactly these rows before the text
        # was written.
        agg = r.get("aggregate")
        n = r.get("count", len(recs))
        if r.get("tool") in ("contacts", "meetings") and agg == "count":
            n = len(recs)
        groups = r.get("groups") or []
        # A note is what the answer knows about its own figure that the
        # figure cannot say: which word narrowed it, and - when a word was
        # read to another - which word was read. Dropping it here left the
        # count to carry that alone, so a total over rows the person did not
        # spell looked like a total over the rows they did.
        tail_note = ("\n*%s*" % r["note"]) if r.get("note") else ""
        # One currency for the whole set is stated on every figure below;
        # a set that mixes currencies reports each separately instead of
        # adding dollars to euros.
        known_cur = _currencies(recs)
        single_cur = (known_cur[0] if len(known_cur) == 1
                      and not _unstated(recs) else None)
        money_field = r.get("sumField") or "amount"
        if agg == "group" and groups:
            show = r.get("show") or "sum"
            body = []
            for g in groups:
                many = "" if g.get("count") == 1 else "s"
                if show == "count":
                    body.append("- %s: %d record%s"
                                % (g.get("key"), g.get("count"), many))
                elif show == "average":
                    body.append("- %s: average %s across %d record%s"
                                % (g.get("key"),
                                   _money_text(g.get("average") or 0,
                                               single_cur),
                                   g.get("count"), many))
                else:
                    body.append("- %s: %s across %d record%s"
                                % (g.get("key"),
                                   _money_text(g.get("sum") or 0, single_cur),
                                   g.get("count"), many))
            return ((_voice(r, "records.group", _GROUP_HEADS)
                     % r.get("groupBy", "value")) + "\n"
                    + "\n".join(body) + tail_note)
        compare = r.get("compare") or {}
        if compare:
            # two totals and the gap between them, each over the rows that
            # mention its own noun; the combined total over both is not one
            # of the two answers, so it is not printed
            a = compare.get("a") or {}
            b = compare.get("b") or {}
            sides = [a, b]
            asked = [str(k).lower() for k in (compare.get("asked") or [])]
            if len(asked) == 2:
                # the question's own order, not the registry's
                by_key = {str(s.get("key")).lower(): s for s in sides}
                if all(k in by_key for k in asked):
                    sides = [by_key[k] for k in asked]
            def _line(side):
                if not side.get("count"):
                    # a named side with no records is said out loud: the
                    # other figure must never be read as covering both
                    return "- %s: no records" % side.get("key")
                if side.get("sums"):
                    # a side that mixes currencies keeps each total apart:
                    # one number here would be dollars added to euros
                    return ("- %s: %s across %d record%s"
                            % (side.get("key"),
                               " + ".join(
                                   ("%s %.2f" % (cur, val)
                                    if cur != "unstated"
                                    else "%.2f (currency unstated)" % val)
                                   for cur, val in side["sums"].items()),
                               side.get("count"),
                               "" if side.get("count") == 1 else "s"))
                cur = side.get("currency") or single_cur
                return ("- %s: %s across %d record%s"
                        % (side.get("key"),
                           _money_text(side.get("sum") or 0, cur),
                           side.get("count"),
                           "" if side.get("count") == 1 else "s"))
            side_curs = {str(s.get("currency")).upper()
                         for s in sides if s.get("currency")}
            if any(s.get("sums") for s in sides) \
                    or compare.get("diff") is None:
                # a mixed side has no one total, so there is no difference
                # to subtract from the other side
                diff = "not comparable across currencies"
            elif len(side_curs) > 1:
                # subtracting a euro total from a dollar total is not a
                # difference, so no number is printed for it
                diff = "not comparable across currencies"
            else:
                diff_cur = next(iter(side_curs)) if side_curs else single_cur
                diff = _money_text(compare.get("diff") or 0, diff_cur)
            return ((_voice(r, "records.compare", _COMPARE_HEADS)
                     % (sides[0].get("key"), sides[1].get("key")))
                    + "\n\n%s\n%s\n\n**Difference: %s**%s"
                    % (_line(sides[0]), _line(sides[1]), diff, tail_note))
        extreme = r.get("extreme") or {}
        if extreme.get("kind"):
            label = ("Cheapest" if extreme["kind"] == "min"
                     else "Most expensive")
            rec = _record_view(r.get("tool"), extreme.get("record") or {})
            if "value" in rec:
                topic = str(rec.get("title", "?"))
                if topic[1:] == topic[1:].lower():
                    topic = topic[:1].lower() + topic[1:]
                line = "Your %s is %s." % (topic, _value_text(rec["value"]))
            else:
                line = _kv_md(rec)
            return _head_body(
                _voice(r, "records.extreme", _EXTREME_HEADS)
                % (label, _money_text(extreme.get("value") or 0, single_cur),
                   n, "" if n == 1 else "s"), line, tail_note)
        if agg == "count":
            head = (_voice(r, "records.count", _COUNT_LEADS)
                    % (n, "" if n == 1 else "s"))
        elif agg == "sum" and r.get("sum") is not None:
            head = (_voice(r, "records.sum", _SUM_LEADS)
                    % (_sum_text(recs, money_field, r["sum"]), n,
                       "" if n == 1 else "s"))
        elif agg == "average" and r.get("average") is not None:
            head = (_voice(r, "records.average", _AVERAGE_LEADS)
                    % (_average_text(recs, money_field, r["average"]), n,
                       "" if n == 1 else "s",
                       _sum_text(recs, money_field, r.get("sum") or 0)))
        else:
            head = ""
        # A figure keeps the shape it had: the number is the answer and the
        # rows are its proof, so one supporting row stays a line. A plain
        # listing is a record set - a list - and a list reads as a table even
        # with one row. Facts stay the exception: a topic lookup ("what is my
        # wifi") answers in one sentence and is not a list.
        table_rows = [(rec, len(seen[line]),
                       [str(x.get("id")) for x in seen[line] if x.get("id")])
                      for rec, line in rows]
        if head or all("value" in row[0] for row in table_rows):
            table = _record_table(table_rows, bool(r.get("show_counts")),
                                  r.get("tool"))
        else:
            table = _kv_table(table_rows, bool(r.get("show_counts")),
                              r.get("tool"))
        body = table if table is not None else "\n".join(out)
        return _head_body(head, body, tail_note)
    if act == "undo":
        return r.get("value") or "Undone."
    if act == "create":
        recs = r.get("records") or ([r["record"]] if r.get("record") else [])
        if r.get("duplicate"):
            rec = r.get("record") or {}
            return (_voice(r, "records.duplicate", _DUPLICATE_LEADS)
                    % _kv_md(rec))
        if len(recs) > 1 and not any("value" in x for x in recs):
            # several items named in one request: say how many landed, then
            # each record's own sentence - never one name glued from two
            note = (" *%s.*" % r["note"]) if r.get("note") else ""
            return (_voice(r, "records.create_many", _CREATE_MANY)
                    % (len(recs), "" if len(recs) == 1 else "s",
                       " ".join(_kv_md(x) for x in recs), note))
        # a caller may report the landed row in `records` alone (the stock
        # note does), and reading only `record` rendered a successful save
        # as "Saved: Nothing on record."
        rec = _record_view(r.get("tool"),
                           r.get("record") or (recs[0] if recs
                                               and isinstance(recs[0], dict)
                                               else {}))
        if "value" in rec:  # facts
            since = _since(rec)
            tail = ("," + since) if since else ""
            if r.get("named_subject"):
                # the record is about someone other than its owner, so the
                # possessive would say "your ana" about a person the owner
                # taught about rather than about themselves
                return (_voice(r, "records.create_named", _CREATE_FACT_NAMED)
                        % (rec.get("title", "?"), rec["value"], tail))
            return (_voice(r, "records.create_fact", _CREATE_FACT)
                    % (rec.get("title", "?"), rec["value"], tail))
        return _voice(r, "records.create", _CREATE_KV) % _kv_md(rec)
    if act in ("edit", "delete", "mark"):
        rec = r.get("record", {})
        if act == "delete" and "value" in rec:
            # a removal is not a new value: say what was there and stop
            return (_voice(r, "records.delete_value", _DELETE_VALUE)
                    % (rec.get("title", "?"), rec["value"]))
        if "value" in rec:
            return (_voice(r, "records.edit_value", _EDIT_VALUE)
                    % (rec.get("title", "?"), rec["value"]))
        lane = {"edit": "records.edit", "delete": "records.delete",
                "mark": "records.mark"}[act]
        palette = {"edit": _EDIT_REC, "delete": _DELETE_REC,
                   "mark": _MARK_REC}[act]
        return _voice(r, lane, palette) % _kv_md(rec, gone=(act == "delete"))
    return out

__all__ = ['_render_b0', '_render_b1', '_render_b2', '_render_b3', '_render_b4', '_render_b5', '_render_b6', '_render_b7', '_render_b8', '_render_b9', '_render_b10', '_render_b11', '_render_b12', '_render_b13', '_render_b14', '_render_b15', '_render_b16', '_render_b17', '_render_b18', '_render_b19', '_render_b20', '_render_b21', '_render_b22', '_render_b23', '_render_b24', '_render_pr', '_render_docs', '_render_done', '_render_parts']
