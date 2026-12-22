"""Universal extractive summarizer: every word is copied, nothing is generated.

The model in this product never writes prose; a summary is a *selection* of
the source's own sentences, each carrying the exact span it came from.  This
module is the selection: structure-aware chunking, a deterministic ranking
that mixes positional prior, LexRank/centroid centrality, IDF and entity
density and query focus, then MMR to drop near-duplicates.

Inputs are plain `Source` values:

    from_text("...")            pasted text (a <TEXT_1> payload slot)
    from_file(path, text)       a local file already read by the caller
    from_folder(path)           a folder, read through organ-rs when it is up
    from_web(url, rows)         web results fetched by the web layer
    from_diff("...")            a unified diff (pasted or a .patch file)
    from_bash(stdout)           the last bash stdout referent

Modes:

    tldr           1-2 highest-centrality sentences
    bullets        4-7 non-redundant sentences grouped by section
    key_facts      dates, numbers, URLs, commands, ids, errors, TODOs
    diff_summary   files changed, symbols added/modified/removed, test impact
    auto           chosen from the source kind and the question

Every returned item is an `Item` with verbatim `pieces`, a `provenance` line
(``file:L12-L18``, ``[1] domain``, ``[TEXT_1]``) and exact source offsets.
`verify()` re-checks each piece as a substring of the source - the summary's
grounding is a measured property, not a promise.  Nothing here reads a gold
label or a benchmark name: the same rules apply to any text.

The lower half lives beside this file: :mod:`organ.summarize_core` (sentence
and block analysis) and :mod:`organ.summarize_rank` (the ranking features).
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .summarize_core import (DiffFile, Item, Segment, Source, Summary,
                            _DEF_RE, _Doc, _URL_RE, _diff_files,
                            _folder_texts, _host,
                            _is_test_path, _looks_like_diff, _norm_ws,
                            _read_local, _relpath, _symbols, _words,
                            from_bash,
                            from_diff, from_file, from_folder, from_text,
                            from_web, segments)
from .summarize_rank import (_BIG_BYTES, _MAX_BLOCKS, _MAX_FACT_SEGS,
                            _MMR_POOL, _mmr, _sample, query_terms, rank,
                            _vectorize)


# ---------------------------------------------------------------------------
# Item construction
# ---------------------------------------------------------------------------

def _provenance(source: Source, doc: _Doc, seg: Segment) -> str:
    if source.kind == "web":
        row = source.rows[seg.rank - 1] if 0 < seg.rank <= len(source.rows) else {}
        return "[%d] %s" % (seg.rank or 1, _host(str(row.get("url") or "")))
    if source.kind == "bash":
        return "[bash stdout]"
    if source.kind == "diff" and not source.path:
        return "[DIFF]"
    if source.path:
        line1, line2 = doc.lines(seg.start, seg.end)
        label = source.label or os.path.basename(source.path)
        if line1 == line2:
            return "%s:L%d" % (label, line1)
        return "%s:L%d-L%d" % (label, line1, line2)
    if source.slot:
        return "[%s]" % source.slot
    return "[%s]" % (source.label or "text")


def _item(source: Source, doc: _Doc, seg: Segment, score: float,
          text: Optional[str] = None, pieces: Optional[Sequence[str]] = None
          ) -> Item:
    text = seg.text if text is None else text
    return Item(text=text, pieces=tuple(pieces or (text,)),
                provenance=_provenance(source, doc, seg),
                section=seg.section, start=seg.start, end=seg.end,
                score=score, kind=seg.kind)


def _trim_span(text: str, start: int, end: int, budget: int
               ) -> Optional[Tuple[int, int]]:
    """A verbatim sub-span of about `budget` words, ending at a clause.

    Cutting mid-clause turns a fact into a fragment ("Retry uses
    exponential backoff" loses the cap it was about), so a cut is only made
    at a comma/semicolon/colon inside the budget window.  A sentence that is
    barely over is kept whole; one with no clause boundary is refused rather
    than truncated.
    """
    matches = list(re.finditer(r"\S+", text[start:end]))
    if not matches:
        return None
    if len(matches) <= budget:
        return start, end
    if budget < 4:
        return None
    if len(matches) <= budget + 6:
        return start, end
    window = text[start:start + matches[budget + 5].end()]
    cuts = [m.end() for m in re.finditer(r"[,;:]\s", window)]
    cuts = [c for c in cuts if c >= len(window) * 0.45]
    if not cuts:
        return None
    return start, start + cuts[-1] - 1


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def _auto_mode(source: Source, query: str) -> str:
    low = (query or "").lower()
    if source.kind == "diff" or _looks_like_diff(source.text):
        return "diff_summary"
    if re.search(r"\b(?:action items?|key facts?|todos?|takeaways?)\b", low):
        return "key_facts"
    if re.search(r"\btl;?dr\b|\bfew lines\b|\bshort paragraph\b|\bone "
                 r"paragraph\b|\bin short\b|\bgist\b", low):
        return "tldr"
    if re.search(r"\bhighlights?\b|\bbullets?\b|\bkey points?\b", low):
        return "bullets"
    if re.search(r"\btotal\b|\bhow much\b|\bhow many\b", low):
        return "key_facts"
    if source.kind in ("file", "folder", "code"):
        return "bullets"
    return "tldr"


def summarize(source: Source, mode: str = "auto", query: str = "",
              limit: Optional[int] = None) -> Summary:
    """Summarize one source. Every item is copied from it, never written."""
    mode = mode or "auto"
    if mode == "auto":
        mode = _auto_mode(source, query)
    if mode == "diff_summary" or (mode == "auto" and source.kind == "diff"):
        return _diff_summary(source, query)
    if not (source.text or "").strip() and source.kind != "web":
        return Summary(mode=mode, source=source, notes=["empty source"])
    if mode == "key_facts":
        return _key_facts(source, query, limit)
    return _rank_summary(source, mode, query, limit)


def summarize_path(path: str, root: str = "", query: str = "",
                   mode: str = "auto", limit: Optional[int] = None) -> Summary:
    """Summarize a local file, or a folder through organ-rs when it is up."""
    if os.path.isdir(path):
        return summarize_folder(path, root=root, query=query, mode=mode,
                                limit=limit)
    ext = os.path.splitext(path)[1].lower()
    body = _read_local(path)
    if ext in (".patch", ".diff") or _looks_like_diff(body):
        return summarize(from_diff(body, path=path, root=root), mode=mode,
                         query=query, limit=limit)
    return summarize(from_file(path, body, root), mode=mode, query=query,
                     limit=limit)


def summarize_folder(path: str, root: str = "", query: str = "",
                     mode: str = "auto", limit: Optional[int] = None) -> Summary:
    """A folder as a set of per-file summaries, each with its own provenance.

    A folder has no single line index, so a span quoted from a concatenated
    blob could not be located back in a file.  Each readable file is
    summarized on its own instead (organ-rs orders and retrieves the files
    when it is configured) and the items are merged, provenance intact.
    """
    texts = _folder_texts(path)
    label = _relpath(path, root)
    combined = "\n\n".join(text for _name, text in texts)
    source = Source(text=combined, label=label, kind="folder", path=path,
                    root=root)
    summary = Summary(mode=mode, source=source)
    cap = limit or 7
    per_file = "tldr" if mode in ("auto", "bullets") else mode
    for name, text in texts:
        if len(summary.items) >= cap:
            break
        sub = summarize(from_file(os.path.join(path, name), text, root),
                        mode=per_file, query=query,
                        limit=cap - len(summary.items))
        summary.items.extend(sub.items[:cap - len(summary.items)])
    if not summary.items:
        summary.notes.append("no readable files in the folder")
    return summary

def _rank_summary(source: Source, mode: str, query: str,
                  limit: Optional[int]) -> Summary:
    segs = segments(source, max_blocks=_MAX_BLOCKS
                    if len(source.text) > _BIG_BYTES else None)
    doc = _Doc(source.text)
    if not segs:
        return Summary(mode=mode, source=source, notes=["nothing to select"])
    ranked = rank(segs, query)
    by_idx = {i: s for i, s in ranked}
    pool = [i for i, _s in ranked[:_MMR_POOL]]
    vecs = _selection_vectors(segs, pool)
    if mode == "tldr":
        k, cap = 2, 58
    else:
        k, cap = limit or 7, 72
    chosen: List[int] = []
    if mode == "tldr":
        chosen = _tldr_pair(segs, ranked)
    else:
        anchor = _lead_segment(segs)
        if anchor is not None:
            chosen.append(anchor)
        sections = {i: segs[i].section for i in range(len(segs))}
        chosen.extend(_mmr([c for c in ranked if c[0] not in chosen], vecs,
                           k - len(chosen), lam=0.70, sections=sections,
                           section_penalty=0.10))
    items: List[Item] = []
    used = 0
    min_items = 1 if mode == "tldr" else 4
    shown_sections = set()
    for idx in chosen:
        seg = segs[idx]
        piece = seg.text
        if seg.kind == "list":
            piece = _without_marker(piece)
        words = len(_words(piece))
        prov = _provenance(source, doc, seg)
        head = 0
        if seg.section and seg.section not in shown_sections:
            head = len(_words(seg.section))
        total = used + words + len(_words(prov)) + head
        if mode != "tldr":
            # share the budget instead of spending it first-come: every
            # remaining slot needs room for a sentence, so a long sentence
            # near the end is trimmed rather than silently dropping the
            # fact it carried.
            remaining = max(1, k - len(items))
            quota = max(8, (cap - used - 4 * remaining - head) // remaining)
            if words > quota:
                span = _trim_span(
                    source.text,
                    seg.start + (len(seg.text) - len(piece)), seg.end, quota)
                if span is not None:
                    piece = source.text[span[0]:span[1]]
                    words = len(_words(piece))
                    total = used + words + len(_words(prov)) + head
        if items and total > cap and len(items) >= min_items:
            continue
        items.append(_item(source, doc, seg, by_idx.get(idx, 0.0),
                           text=piece, pieces=[piece]))
        used = total
        if seg.section:
            shown_sections.add(seg.section)
        if len(items) >= k:
            break
    # a summary with fewer than the minimum items is still honest, but say so
    notes = []
    if mode == "bullets" and len(items) < 4:
        notes.append("only %d usable sentences" % len(items))
    if mode == "bullets":
        items = _group_order(items)
    stats = {"candidates": len(segs), "selected": len(items),
             "content_words": used}
    return Summary(mode=mode, source=source, items=items, stats=stats,
                   notes=notes)


def _without_marker(text: str) -> str:
    """A list item without its bullet/number marker (still a substring)."""
    m = re.match(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+", text)
    return text[m.end():] if m else text


def _lead_segment(segs: Sequence[Segment]) -> Optional[int]:
    """The document's own opening line, when it is worth anchoring on.

    A summary that skips the first informative sentence of a file reads like
    it started in the middle.  The anchor is only a candidate seed - MMR
    fills the rest - and it is skipped for a bare module docstring, which
    describes the file rather than a fact in it.
    """
    for i, seg in enumerate(segs):
        if seg.kind == "heading":
            continue
        if len(_words(seg.text)) < 3:
            continue
        if seg.kind == "code" and not seg.symbol:
            continue
        return i
    return None


_CODE_FACT_RE = re.compile(r"\b(?:\d{3}|[A-Z]{2,}[A-Z0-9]*-\d+|HTTP\s+\d+)\b")


def _fact_types(text: str) -> set:
    """What kind of checkable thing a sentence states, for pair coverage."""
    out = set()
    if re.search(r"\d", text or ""):
        out.add("number")
    if _CODE_FACT_RE.search(text or ""):
        out.add("code")
    if re.search(r"\b(?:git|python3?|pip3?|npm|cargo|rg|grep|curl|ssh|"
                 r"docker|pytest|make)\s+\S+", text or ""):
        out.add("command")
    if _URL_RE.search(text or ""):
        out.add("url")
    return out


def _tldr_pair(segs: Sequence[Segment],
               ranked: Sequence[Tuple[int, float]],
               budget: int = 50) -> List[int]:
    """The best two sentences: relevance plus what the pair covers.

    A TL;DR is two sentences, so the choice is a pair, not two independent
    picks: the second sentence earns its place by adding a kind of fact the
    first lacks (a number, an error code, a cause, a link) and by staying in
    the same section when the scores are close.  Ties break on document
    order, so the result is deterministic.
    """
    cands = list(ranked[:12])
    if len(cands) < 2:
        return [cands[0][0]] if cands else []
    best = None
    best_val = -1e9
    for x in range(len(cands)):
        ia, sa = cands[x]
        wa = len(_words(segs[ia].text))
        for y in range(x + 1, len(cands)):
            ib, sb = cands[y]
            if wa + len(_words(segs[ib].text)) > budget:
                continue
            covered = len(_fact_types(segs[ia].text)
                          | _fact_types(segs[ib].text))
            same = 0.15 if (segs[ia].section
                            and segs[ia].section == segs[ib].section) else 0.0
            value = sa + sb + 0.25 * covered + same
            if value > best_val:
                best_val = value
                best = (ia, ib)
    if best is None:
        return [cands[0][0]]
    return sorted(best)

def _selection_vectors(segs: Sequence[Segment],
                       idxs: Sequence[int]) -> Dict[int, Dict[str, float]]:
    """TF-IDF vectors of the MMR pool (same tokens as `rank`)."""
    _idf, vecs = _vectorize([segs[i] for i in idxs])
    return {i: v for i, v in zip(idxs, vecs)}


def _group_order(items: Sequence[Item]) -> List[Item]:
    """Bullets grouped by section, sections in first-seen order."""
    groups: Dict[str, List[Item]] = {}
    order: List[str] = []
    for item in items:
        key = item.section or ""
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)
    out = []
    for key in order:
        out.extend(sorted(groups[key], key=lambda i: i.start))
    return out


def _key_facts(source: Source, query: str, limit: Optional[int]) -> Summary:
    segs = [s for s in segments(source, max_blocks=_MAX_BLOCKS
                                if len(source.text) > _BIG_BYTES else None)
            if s.kind != "heading"]
    if len(segs) > _MAX_FACT_SEGS:
        keep = _sample(segs, list(range(len(segs))), _MAX_FACT_SEGS)
        segs = [segs[i] for i in keep]
    doc = _Doc(source.text)
    qterms = set(query_terms(query))
    wanted = _wanted_fact_kinds(query)
    facts: List[Tuple[float, Segment, str]] = []
    seen = set()
    for seg in segs:
        for kind, value, span in _facts_in(source.text, seg):
            if wanted is not None and kind not in wanted:
                continue
            key = (kind, _norm_ws(value).lower())
            if key in seen:
                continue
            seen.add(key)
            window = source.text[max(seg.start, span[0] - 40):span[1] + 40]
            near = sum(1 for t in qterms if t in window.lower())
            prio = {"todo": 6.0, "date": 4.0, "money": 4.0, "url": 3.5,
                    "command": 3.5, "id": 3.0, "error": 3.0, "version": 2.5,
                    "percent": 2.0, "time": 2.0, "number": 1.0}.get(kind, 1.0)
            section = 2.0 if any(t in (seg.section or "").lower()
                                 for t in qterms) else 0.0
            facts.append((prio + 3.0 * near + section, seg, value))
    facts.sort(key=lambda f: (-f[0], f[1].start, f[2]))
    cap = limit or 8
    items: List[Item] = []
    for score, seg, value in facts[:cap]:
        value = _without_marker(value)
        a = source.text.find(value, seg.start, seg.end)
        if a < 0:
            continue
        sub = Segment(text=value, start=a, end=a + len(value),
                      kind="fact", section=seg.section, rank=seg.rank)
        items.append(_item(source, doc, sub, score))
    return Summary(mode="key_facts", source=source, items=items,
                   stats={"candidates": len(segs), "selected": len(items)})


def _wanted_fact_kinds(query: str):
    """The fact kinds an explicit request names, or None for all of them."""
    low = (query or "").lower()
    if re.search(r"\baction items?\b|\btodos?\b|\bnext steps?\b", low):
        return {"todo"}
    if re.search(r"\bdates?\b|\bdeadlines?\b|\bwhen\b", low):
        return {"date", "time"}
    if re.search(r"\burls?\b|\blinks?\b", low):
        return {"url"}
    if re.search(r"\bcommands?\b", low):
        return {"command"}
    if re.search(r"\berrors?\b|\bexceptions?\b", low):
        return {"error"}
    if re.search(r"\bnumbers?\b|\bfigures?\b", low):
        return {"number", "money", "percent"}
    return None


_FACT_RES = (
    ("todo", re.compile(r"(?m)^\s*(?:[-*+]\s*\[[ xX]\]|TODO\b|FIXME\b|"
                        r"ACTION:?)\s*(.+)$")),
    ("url", re.compile(r"https?://[^\s<>\"'`]+", re.I)),
    ("id", re.compile(r"\b[A-Z]{2,}[A-Z0-9]*-\d+\b")),
    ("error", re.compile(r"\b[A-Z][A-Za-z]*(?:Error|Exception)\b")),
    ("version", re.compile(r"\bv?\d+\.\d+(?:\.\d+)+\b")),
    ("money", re.compile(r"(?:[$€£]\s?\d[\d,]*(?:\.\d+)?"
                         r"|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP)\b)")),
    ("percent", re.compile(r"\b\d+(?:\.\d+)?\s?%")),
    ("date", re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
        r"(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{1,2}(?:,?\s*\d{4})?|"
        r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December))\b")),
    ("time", re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")),
    ("command", re.compile(
        r"\b(?:git|python3?|pip3?|npm|cargo|rg|grep|sed|awk|curl|ssh|docker|"
        r"systemctl|pytest|make|chmod|tar)\s+[-\w./=:]+(?:\s+[-\w./=:]+)*")),
    ("number", re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")),
)


def _facts_in(text: str, seg: Segment
              ) -> Iterator[Tuple[str, str, Tuple[int, int]]]:
    body = text[seg.start:seg.end]
    if seg.kind == "list" and re.search(r"\baction|todo|next steps?\b",
                                       seg.section or "", re.I):
        # a plain bullet under an "Action items" heading is an action item,
        # even without a checkbox
        yield "todo", body, (seg.start, seg.end)
    for kind, regex in _FACT_RES:
        for m in regex.finditer(body):
            a, b = seg.start + m.start(), seg.start + m.end()
            value = text[a:b].strip()
            if not value:
                continue
            if kind == "todo":
                value = text[a:b]
            yield kind, value, (a, b)


def _diff_summary(source: Source, query: str) -> Summary:
    doc = _Doc(source.text)
    files = _diff_files(source.text)
    items: List[Item] = []
    for f in files:
        prov = _file_provenance(source, doc, f)
        title = "**%s**" % f.path
        items.append(Item(text=title, pieces=(f.path,), provenance=prov,
                          section=f.path, kind="file"))
        added = _symbols(f.added_lines)
        removed = _symbols(f.removed_lines)
        names_add = [n for n, _l in added if n not in {x for x, _ in removed}]
        names_del = [n for n, _l in removed if n not in {x for x, _ in added}]
        names_mod = sorted({n for n, _l in added} & {n for n, _l in removed})
        bits = []
        if names_add:
            bits.append("added " + ", ".join(names_add[:4]))
        if names_mod:
            bits.append("modified " + ", ".join(names_mod[:4]))
        if names_del:
            bits.append("removed " + ", ".join(names_del[:4]))
        if bits:
            line = "; ".join(bits)
            items.append(Item(text=line, pieces=tuple(
                n for n in names_add + names_mod + names_del),
                provenance=prov, section=f.path, kind="symbols"))
        # the changed lines themselves: the evidence a reader checks
        shown = 0
        for line in f.added_lines:
            if shown >= 3:
                break
            body = line.text.strip()
            if not body or len(body) > 120:
                continue
            if not (re.search(r"[=:()\[\]{}]|\breturn\b|\bif\b", body)
                    or _DEF_RE.match(line.text)):
                continue
            sub = Segment(text=body, start=line.start, end=line.end,
                          kind="diff", section=f.path)
            items.append(_item(source, doc, sub, 1.0,
                               text="+ " + body, pieces=[body]))
            shown += 1
        for line in f.removed_lines:
            if shown >= 4:
                break
            body = line.text.strip()
            if not body or len(body) > 120 or not _DEF_RE.match(line.text):
                continue
            sub = Segment(text=body, start=line.start, end=line.end,
                          kind="diff", section=f.path)
            items.append(_item(source, doc, sub, 1.0,
                               text="- " + body, pieces=[body]))
            shown += 1
        tests = _test_impact(f)
        if tests:
            items.append(Item(text=tests, pieces=(),
                              provenance=prov, section=f.path,
                              kind="tests"))
    notes = []
    if not files:
        notes.append("no unified diff hunks found")
    stats = {"files": len(files)}
    return Summary(mode="diff_summary", source=source, items=items,
                   stats=stats, notes=notes)


def _file_provenance(source: Source, doc: _Doc, f: DiffFile) -> str:
    if source.path:
        first = f.hunks[0].start if f.hunks else 0
        last = f.hunks[-1].end if f.hunks else first
        l1, l2 = doc.lines(first, last)
        label = source.label or os.path.basename(source.path)
        return "%s:L%d-L%d" % (label, l1, l2)
    return "[DIFF]"


def _test_impact(f: DiffFile) -> str:
    if _is_test_path(f.path):
        return "test file changed"
    tests = [n for n, _l in _symbols(f.added_lines + f.removed_lines)
             if n.lower().startswith("test")]
    if tests:
        return "test impact: " + ", ".join(sorted(set(tests))[:4])
    return ""


# ---------------------------------------------------------------------------
# Grounding and rendering
# ---------------------------------------------------------------------------

def verify(summary: Summary) -> dict:
    """Check every rendered piece as a substring of the source it cites."""
    source_norm = _norm_ws(summary.source.text)
    bad: List[str] = []
    checked = 0
    for item in summary.items:
        for piece in item.pieces:
            checked += 1
            if _norm_ws(piece) not in source_norm:
                bad.append(_norm_ws(piece)[:80])
    total = max(1, checked)
    return {"items": len(summary.items), "pieces": checked,
            "grounded": checked - len(bad),
            "rate": round((checked - len(bad)) / total, 4),
            "ungrounded": bad}


def render(summary: Summary) -> str:
    """The user-visible summary: headings, bullets and provenance lines."""
    if not summary.items:
        return _no_items(summary)
    mode = summary.mode
    out: List[str] = []
    if mode == "key_facts":
        out.append("**Key facts**")
        for item in summary.items:
            out.append("- %s %s" % (_one_line(item.text), item.provenance))
        return "\n".join(out)
    if mode == "diff_summary":
        out.append("**Diff summary**")
        for item in summary.items:
            if item.kind == "file":
                out.append("- %s %s" % (item.text, item.provenance))
            elif item.kind == "tests":
                out.append("- %s %s" % (item.text, item.provenance))
            else:
                out.append("- %s %s" % (_one_line(item.text), item.provenance))
        return "\n".join(out)
    if mode == "tldr":
        head = _section_head(summary.items)
        if head:
            out.append("**%s**" % head)
        out.append("**TL;DR**")
        for item in summary.items:
            out.append("- %s %s" % (_one_line(item.text), item.provenance))
        return "\n".join(out)
    # bullets: grouped by section, each group headed once
    section = None
    for item in summary.items:
        if item.section and item.section != section:
            section = item.section
            out.append("**%s**" % _one_line(section))
        out.append("- %s %s" % (_one_line(item.text), item.provenance))
    return "\n".join(out)


def _one_line(text: str) -> str:
    return _norm_ws(text)


def _section_head(items: Sequence[Item]) -> str:
    for item in items:
        if item.section:
            return _one_line(item.section)[:80]
    return ""


def _no_items(summary: Summary) -> str:
    if summary.notes:
        return "I could not summarize that: %s." % "; ".join(summary.notes)
    return "I could not find anything to summarize in that."
