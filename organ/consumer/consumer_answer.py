# ruff: noqa: F405  # star re-exports consumer_text names
"""Middle retrieval helpers and per-type answer branches.

Split out of consumer_extract.py: the disposition/what-is machinery and
one helper per question type, each returning the branch's triple (or
None to fall through). The dispatcher in consumer_extract.answer keeps
the head - normalisation, span setup, sequencing.
"""
import html as _html_mod
import os
import re

try:
    from .consumer_arch import _mmd_label, diagram_answer  # noqa: F401
    from .consumer_text import *  # noqa: F401,F403,F405
    from .consumer_text import _rs_match_sel
except ImportError:
    from consumer_arch import _mmd_label, diagram_answer  # noqa: F401
    from consumer_text import *  # noqa: F401,F403,F405
    from consumer_text import _rs_match_sel


def preference_answer(q, ctx, L=None):
    """Preference branch: compose an answer from the person's mined profile.

    The pipeline lives in consumer_preference (profile -> selection ->
    rubric plan -> composer/self-check). It is imported here, lazily, for
    two reasons: consumer_extract imports this module and the branch, and a
    deployment without the preference modules must still answer every other
    question. None means "no better answer than the existing paths", never
    "I could not decide", so the caller's order is unchanged when it fires.
    """
    try:
        from .consumer_preference import answer_preference
    except ImportError:
        from consumer_preference import answer_preference
    return answer_preference(q, ctx, L=L)


def _sentences(text):
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]


def _sent_with(chunks, want):
    """First complete sentence (<= 240 chars) naming any variant of the term
    (h59 and h059 are the same rule); hard-wrapped lines are joined first."""
    for s in _sentences(" ".join(chunks).replace("`", "")):
        if any(w in s.lower() for w in want):
            return s if len(s) <= 240 else None
    return None


def defined_in(d, ctx, ident):
    """True when some span defines ident with a heading line. The ask-back CTA
    promises an answer, so it must only point at terms that have one."""
    low = ident.lower()
    for s0, s1, _h in ctx["spans"]:
        for ln in d[s0:s1].split("\n"):
            st = ln.lstrip()
            if st.startswith("#") and not _file_header(st) and low in st.lower():
                return True
    return False


_DISP_VERB = re.compile(r"\b(?:remov\w*|retir\w*|reserv\w*|renam\w*|replac\w*|"
                        r"supersed\w*|skipp\w*|dropp\w*|drops\b|discontinu\w*|deprecat\w*|"
                        r"merg\w*)\b", re.I)


def _row_cells(st):
    return [c.strip(" `*") for c in st.strip().strip("|").split("|")]


def _table_roles(lines, i):
    """Column roles from the header of the table containing data row i.
    Only a header that names 'old' and 'new' columns (a rename mapping)
    produces roles; anything else is not a mapping table."""
    j = i - 1
    while j >= 0 and lines[j].strip().startswith("|"):
        j -= 1
    if j + 1 >= i - 1:
        return []
    roles = [c.lower() for c in _row_cells(lines[j + 1])]
    return roles if "old" in roles and "new" in roles else []


def disposition_answer(d, ctx, want, idents):
    """What the archive says happened to a term with no definition page: a
    rename row in an Old->New mapping table, or a prose sentence pairing the
    term with a disposition verb (removed, retired, reserved, skipped,
    replaced, deprecated...). Returns (value, span, cta_ident) or None when
    the archive genuinely says nothing about the term."""
    for s0, s1, hdr in ctx["spans"]:
        tx = d[s0:s1]
        lines = tx.split("\n")
        for i, ln in enumerate(lines):
            st = ln.strip()
            if not any(w in st.lower() for w in want):
                continue
            if st.startswith("|"):
                roles = _table_roles(lines, i)
                cells = _row_cells(st)
                for j, c in enumerate(cells):
                    if c.lower() not in want or j >= len(roles):
                        continue
                    if roles[j] == "old" and j + 1 < len(cells) \
                            and roles[j + 1] == "new":
                        return ("%s has no definition page in the archive - "
                                "it was renamed to %s."
                                % (", ".join(idents), cells[j + 1]),
                                (tx, hdr), cells[j + 1])
                    if roles[j] == "new" and j > 0 and roles[j - 1] == "old":
                        return ("%s has no definition page in the archive - "
                                "it is the new id for %s."
                                % (", ".join(idents), cells[j - 1]),
                                (tx, hdr), cells[j - 1])
                continue
            c = md_clean(st).strip()
            if _file_header(st) or c.lower().startswith("see "):
                continue
            for s in _sentences(c.replace("`", "")):
                low = s.lower()
                if any(w in low for w in want) and _DISP_VERB.search(s):
                    return ("%s has no definition page in the archive - %s"
                            % (", ".join(idents), s), (tx, hdr), None)
    return None


def ident_sentence(tx, want):
    """First prose sentence in tx that names any variant of the term; None
    when the only mentions are tables, headings, code, comments, emoji lines
    or See-stubs - those are not explanatory claims about the term."""
    fence = False
    para = []
    skip_wrap = False      # a wrapped bullet's continuation is a fragment
    for ln in tx.split("\n"):
        st = ln.strip()
        if st.startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        if not st:
            if para:
                s = _sent_with(para, want)
                if s:
                    return s
                para = []
            skip_wrap = False
            continue
        if st.startswith(("#", "|", "<!--")) or any(ord(c) >= 0x2000 for c in st):
            continue
        if _file_header(st):
            continue
        if len(re.findall(r"\b[A-Z]\d{2,}\b", st[:60])) > 2:
            continue          # an id-list line is an index, not prose: citing
                              # it as a definition answers with a table row
        c = md_prose(st).strip()
        if c.lower().startswith("see "):
            continue
        if st.startswith(("-", "*", ">")):
            s = _sent_with([c], want)      # a bullet is its own paragraph
            if s:
                return s
            skip_wrap = st[0] in "-*"
            continue
        if skip_wrap:
            skip_wrap = False
            continue
        if any(w in st.lower() for w in want):
            para.append(c)
        elif para and not re.search(r"[.!?][\"')\]]*$", para[-1].rstrip()):
            # the sentence wraps onto this line ("...reads history and" /
            # "keeps the count"): keep it whole or the extra cites a fragment
            para.append(c)
    return _sent_with(para, want) if para else None


def _code_fragment(line):
    """True for a line that is code or markup, not prose defining a term."""
    st = (line or "").strip()
    if not st:
        return False
    if st.startswith(("<", "</", "|", "```", "$ ", "> ")):
        return True
    return bool(re.match(r"^[^A-Za-z]*(?:echo|cat|cd|ls|cp|mv|rm|grep|sed)\b", st)) \
        or st.count("|") >= 2 or bool(re.search(r"[;{}=]", st) and st.count(" ") < 8)


def _defines_sentence(tx, line, wstems):
    """True when the span carries a prose sentence where the term is the subject."""
    try:
        lines = tx.split("\n")
        i = lines.index(line)
    except ValueError:
        return False
    for l2 in lines[i:i + 6]:
        st = l2.strip()
        if not st or st.startswith(("<", "|", "```", "-", "*", "#", "<!--")):
            continue
        words = [token_stem(m.group(0)) for m in re.finditer(r"[A-Za-z]+", st)]
        if any(w in wstems for w in words[:3]) and st.endswith("."):
            return True
    return False


def whatis_text(tx, ln, hdr=None, depth=False):
    """Condensed definition paragraph for a term. The heading names the term;
    the section under it is condensed into one paragraph: its metadata bullets
    (severity, category, pattern) as a compact clause, then the defining
    sentence plus the sentences that carry use/purpose information. Code
    fences, tables, emoji markers and other headings stay out of prose."""
    head = md_clean(ln)
    if not ln.lstrip().startswith("#"):
        # a prose hit, not a section: trim to a sentence boundary (a 300-char
        # axe through the middle reads like corruption) and title it with the
        # file it came from
        stub = head[:400]
        cut = stub.rfind(". ")
        if cut > 120:
            stub = stub[:cut + 1]
        elif not stub.endswith("."):
            stub = stub.rstrip(" .") + "..."
        if hdr:
            stub = "**%s**\n\n%s" % (hdr, stub)
        return stub
    # the ingest file header ("### name (text)") is packaging, not a definition:
    # the section is still the file, but the paragraph opens on content, not
    # on the filename
    file_header = re.match(r"^### .*\((?:text|code)\)\s*$", ln.strip())
    meta, prose, fence = [], [], False
    # a wrapped bullet continues on the next line without its marker; that
    # continuation is a fragment ("surface a person must read"), not prose
    skip_wrap = False
    for l2 in _whatis_section(tx, ln):
        st = l2.strip()
        if st.startswith("```"):
            fence = not fence
            continue
        if fence or st.startswith("|"):
            continue
        if not st:
            skip_wrap = False             # a blank line ends the bullet
            continue
        if st.startswith("<!--") or st.startswith("-->"):
            continue                       # comment lines are metadata, not prose
        if any(ord(c) >= 0x2000 for c in st):
            continue                       # emoji flag/mark lines are examples, not prose
        m = re.match(r"^[-*]\s+\*\*([^*:]{2,20}):\*\*\s*(.+)$", st)
        if m:
            v = md_prose(m.group(2)).strip(" .")
            if len(v) > 200:              # Conditions are long; 70 cut them mid-clause
                v = _wordtrim(v, 200)
            meta.append((m.group(1).strip(), v))
            skip_wrap = True
            continue
        if st.startswith(("-", "*", ">", "#")):
            skip_wrap = st[0] in "-*"
            continue
        if skip_wrap:
            skip_wrap = False
            continue
        skip_wrap = False
        prose.append(st)
    keep = []
    # code spans survive the sentence split: park the backticks on a control
    # char so a `.` inside code never cuts a sentence, then restore them
    for s in _sentences(" ".join(prose).replace("`", "\x01")):
        s = s.replace("\x01", "`")
        if len(re.findall(r"\b[A-Z]\d{2,}\b", s[:60])) > 2:
            continue             # an id-list sentence is an index row, not a
                                 # definition; the next real sentence is the one
        low = s.lower()
        if len(keep) < (6 if depth else 2):
            keep.append(s)                 # the opening sentences are the definition
        elif not depth and len(keep) < 3 and re.search(
                r"\b(use[sd]?|using|example|when|because|must|should|purpose)\b", low):
            keep.append(s)
        if sum(len(x) for x in keep) > (1400 if depth else 420):
            break
    # markdown output: a bold title line, an italic meta line, the definition
    # paragraph, then Pattern/Condition as bullets - a raw regex in flowing
    # prose is unreadable, in `backticks` it is the clearest thing on the page
    mi = dict(meta)
    sev = mi.get("Severity", "").strip()
    m0 = re.match(r"([A-Za-z]+)", sev)
    sevv = (m0.group(1) if m0 else sev).strip()
    # the weight parens may carry qualifiers ("(weight 0 on members)") - the
    # number is the weight, the rest stays with the severity it qualifies
    wtm = re.search(r"\(weight (\d+)[^)]*\)", sev)
    wt = wtm.group(1) if wtm else None
    # anything beyond "WORD (weight N ...)" is a conditional escalation
    # ("MEDIUM (weight 0 on members); HIGH when a takeover happens"): keep it
    # whole in one segment - truncating it and gluing on "severity" produced
    # "HIGH when a curated payload or takeover... severity"
    tail = sev[m0.end():] if m0 else ""
    cond = re.sub(r"\(\s*weight \d+[^)]*\)", "", tail).strip(" ;.,")
    parts = []
    if file_header and hdr:
        parts.append("**%s**" % hdr)   # the section is the whole file: its name is the title
    elif not file_header:
        parts.append("**%s**" % head.rstrip(" ."))
    metas = []
    mv = lambda v: v.replace("`", "").replace("*", "").strip()  # noqa: E731
    if mi.get("Category") and sevv and not cond:
        metas.append("%s rule" % mv(mi["Category"]))
        metas.append("%s severity" % mv(sevv))
        if wt:
            metas.append("weight %s" % wt)
    elif sevv:
        if mi.get("Category"):
            metas.append("%s rule" % mv(mi["Category"]))
        metas.append(_wordtrim("severity: " + sev, 120))
    elif mi.get("Category"):
        metas.append(mv(mi["Category"]))
    other = [(k, v) for k, v in meta
             if k not in ("Severity", "Category", "Pattern", "Condition",
                          "Description", "Note", "Notes")]
    for kv in other[:3]:
        metas.append(_wordtrim("%s: %s" % (kv[0], mv(kv[1])), 90))
    if hdr and not file_header:
        metas.insert(0, "from %s" % hdr)   # cite the defining file up front
    if metas:
        parts.append("*%s*" % " · ".join(metas))
    if keep:
        # dangling verb-initial fragments ("Must come before R099...") become
        # sentences wherever they sit in the paragraph, not only up front
        out_s = []
        for s in keep:
            if re.match(r"^(Must|Should|Cannot)\b", s):
                s = "It " + s[0].lower() + s[1:]
            out_s.append(s)
        k0 = out_s[0]
        mv = re.match(r"^([A-Z][a-z]+es)\b", k0)
        if mv and mv.group(1) not in ("These", "Those", "Sometimes"):
            k0 = "It " + k0[0].lower() + k0[1:]
        out_s[0] = k0
        para = " ".join(out_s)
        if para and para[0].islower():
            para = para[0].upper() + para[1:]
        if len(para) > 520:                # trim to a sentence boundary, not mid-word
            cut = para[:520].rfind(". ")
            para = (para[:cut].rstrip(" .") + ".") if cut > 200 else para[:520].rstrip() + "..."
        parts.append(para)
    bullets = []
    if mi.get("Pattern"):
        bullets.append("- **Pattern:** `%s`" % mi["Pattern"].replace("`", ""))
    if mi.get("Condition"):
        bullets.append("- **Fires when:** %s" % mi["Condition"])
    # a Description is prose, not a meta clause: crammed into the italic line
    # it truncated mid-sentence ("A unit staged...") - it reads as its own line
    if mi.get("Description"):
        bullets.append("- **Description:** %s" % _wordtrim(mi["Description"], 220))
    if mi.get("Note") or mi.get("Notes"):
        bullets.append("- **Note:** %s" % _wordtrim(mi.get("Note") or mi.get("Notes"),
                                                   220))
    if bullets:
        parts.append("\n".join(bullets))
    return "\n\n".join(parts).strip()

def near(text, pat, positions, radius=140):
    positions = list(positions)
    matches = [(m.start(), m.group(1)) for m in pat.finditer(text)]
    idx = _rs_match_sel(positions, [m[0] for m in matches], radius, 0)
    if idx is not None:
        return [matches[i][1] for i in idx]
    return [m.group(1) for m in pat.finditer(text)
            if any(p - radius <= m.start() <= p + radius for p in positions)]

def closest(text, pat, positions, radius=140):
    """Per anchor match, the nearest pattern hit only: 'runs out on X, decision by Y'
    answers X, instead of manufacturing a conflict between X and Y."""
    positions = list(positions)
    matches = [(m.start(), m.group(1)) for m in pat.finditer(text)]
    idx = _rs_match_sel(positions, [m[0] for m in matches], radius, 1)
    if idx is not None:
        # an empty group is not a value: the Python loop updates its best
        # distance but never appends a falsy match
        return [matches[i][1] for i in idx if matches[i][1]]
    out = []
    for p in positions:
        best, bd = None, 10 ** 9
        for m in pat.finditer(text):
            if p - radius <= m.start() <= p + radius:
                d = abs(m.start() - p)
                if d < bd:
                    bd, best = d, m.group(1)
        if best:
            out.append(best)
    return out

def numbers_in(text):
    """(value, following-word) for every number - digit runs or the NUM word map (one..ten).
    The following word carries the unit in the answer ('3 -> 5 weeks')."""
    out = []
    for m in re.finditer(r"\d+|[A-Za-z]+", text):
        t = m.group(0)
        if t.isdigit():
            val = int(t)
        elif t.lower() in NUM:
            val = NUM[t.lower()]
        else:
            continue
        nxt = re.search(r"[A-Za-z]+", text[m.end():m.end() + 15])
        out.append((val, nxt.group(0).lower() if nxt else ""))
    return out

# question-input repair before anything else touches the text: collapse stray
# whitespace, glue "R 104"/"R-104"/"R.104" into R104 (the ident machinery needs
# the digits attached to the prefix), and fix the common question-word typos.
# Question typos land here, not in the archive: the archive stays byte-honest.
TYPO_Q = {
    "waht": "what", "whcih": "which", "hwen": "when",
    "wahts": "what is", "whats": "what is", "whens": "when is",
    "whos": "who is", "hows": "how is", "wheres": "where is",
}


_LIST_RE = re.compile(r"\b(?:list|show|enumerate|explain|describe|tell me about)\b"
                      r"[^.?!]*?\b(?:all|every)\b\s+"
                      r"(?:the\s+|me\s+)?([a-z0-9 *-]+?)\s*\??$", re.I)
_WHICH_RE = re.compile(r"\b(?:which|what)\s+([a-z0-9 *-]+?)\s+"
                       r"(?:are there|exist|do we have|do you have)\b", re.I)
_WHATARE_RE = re.compile(r"\bwhat\s+are\s+(?:the\s+|all\s+|our\s+)?"
                         r"([a-z0-9 *-]+?)\s*\??$", re.I)
# a singular what-is over an id family is still the roster: "what is the
# G series" names a family, not one subject - the whatis branch would hunt
# a defining line for "g series" that no archive states
_WHATIS_FAM_RE = re.compile(r"\bwhat\s+is\s+(?:the\s+|all\s+|our\s+)?"
                            r"([a-z0-9 *-]+?)\s*\??$", re.I)
_HOWFAM_RE = re.compile(r"\bhow\s+(?:do|does|did)\s+(?:the\s+|all\s+|our\s+)?"
                        r"([a-z0-9 *-]+?)\s+(?:work|works|operat\w*|"
                        r"functio\w*)\b\s*\??$", re.I)
_HOWMANY_RE = re.compile(r"\bhow\s+many\s+([a-z0-9 *-]+?)\s*\??$", re.I)
_EXPLAIN_RE = re.compile(r"\b(?:explain|describ\w*|with\s+(?:an\s+|their\s+)?expl\w*)\b",
                         re.I)
_TAIL_RE = re.compile(r"\s*\b(?:are there|is there|exist|do we have|do you have|"
                      r"with\s+(?:an\s+|their\s+)?expl\w*|in detail|please|"
                      r"now|exactly)\b.*$", re.I)
_KIND = re.compile(r"(rules?|findings?|checks?|gates?|policies|controls?|"
                   r"requirements?|thresholds?|categories)")
_FAM = re.compile(r"\b([a-z])[\s-]*(?:series|class|family|group)\b|"
                  r"\b([a-z])\s+(?:rules?|findings?|checks?|gates?)\b|"
                  r"\b([a-z])(?:\d{1,4}|xx+)\b")


def q_list(q):
    """An enumeration question: 'list me all R series rules', 'which rules
    exist', 'explain to me all g rules', 'how many R rules are there'.
    Returns (family_letter_or_None, subject, explain, count) for a list
    request, None otherwise. The subject must name an id family (a letter
    series, 'R1xx', 'R rules') or a plural kind word - 'show the shopping
    list' names neither and stays with the tool layer."""
    explain = bool(_EXPLAIN_RE.search(q))
    count = False
    m = _LIST_RE.search(q) or _WHICH_RE.search(q) or _WHATARE_RE.search(q)
    if not m:
        m2 = _HOWMANY_RE.search(q)
        if m2 is not None:
            m, count = m2, True
        else:
            # the family shapes: a singular what-is over a family, or a
            # how-works plural - both name the roster, not one subject
            m3 = _WHATIS_FAM_RE.search(q) or _HOWFAM_RE.search(q)
            if m3 is None:
                return None
            subj3 = _TAIL_RE.sub("", m3.group(1).strip().lower()).strip()
            # only a SERIES WORD names the roster ("the g series"); an id-
            # shaped subject ("h017", "g15") is one component - the whatis
            # branch owns it
            if not re.match(r"^[a-z][\s-]*(?:series|class|family|group)s?"
                            r"\s*$", subj3):
                return None
            fam3 = _FAM.search(subj3)
            if not fam3:
                return None
            letter3 = (fam3.group(1) or fam3.group(2)
                       or fam3.group(3)).upper()
            # "how do X work" asks for the mechanism: the explained roster
            return (letter3, subj3, _HOWFAM_RE.search(q) is not None, False)
    if m is None:
        return None
    subj = _TAIL_RE.sub("", m.group(1).strip().lower()).strip()
    fam = _FAM.search(subj)
    if not fam:
        if not _KIND.search(subj):
            return None
        return (None, subj, explain, count)
    return ((fam.group(1) or fam.group(2) or fam.group(3)).upper(), subj,
            explain, count)


def _kind_noun(subj):
    m = _KIND.search(subj)
    return m.group(1) if m else "ids"


def _known_ids_hint(q, d, spans):
    """When the question names something id-shaped that the archive does
    not define, the ids it DOES define are the honest next offer: a real
    roster of what exists, never a guess at what was meant."""
    m = re.search(r"\b([A-Za-z])[\s¿?*#.,;-]*\??\s*$", q.strip())
    if not m:
        return None
    letter = m.group(1).upper()
    ids = set()
    for s0, s1, _h in spans:
        for hm in re.finditer(r"^#{1,6}\s+(%s0*\d{1,3})\b" % re.escape(letter),
                              d[s0:s1], re.M):
            ids.add(hm.group(1))
    if len(ids) < 2:
        return None
    return ("known %s-ids: %s - ask about one of those"
            % (letter, ", ".join(sorted(ids)[:12])))


def resolve_bare_number(q, ctx):
    """'explain rule 116' - a bare number after a kind word. When exactly one
    id family in the archive owns those digits the question is rewritten to
    that ident before the gates run (the kind word must never become a stem:
    the subject_words fallback reintroduces stripped structure words); several
    families is a question back, none is an honest refusal."""
    kn = re.search(r"\b(?:rules?|findings?|gates?|checks?|items?)\s+(\d{1,4})\b",
                   q.lower())
    if not kn or re.search(r"\b[A-Za-z]\d{1,4}\b", q):
        return q, None          # no bare number, or an ident is already named
    num = kn.group(1)
    d = ctx["doc"].decode("latin-1")
    fam = set()
    for s0, s1, _h in ctx["spans"]:
        for m2 in re.finditer(r"\b([A-Za-z])0*%s\b" % re.escape(num), d[s0:s1]):
            fam.add(m2.group(1).upper())
    if len(fam) == 1:
        return q.replace(kn.group(0), fam.pop() + num, 1), None
    if not fam:
        return None, "no id %s in the archive" % num
    return None, ("ambiguous: %s - name the series"
                  % " or ".join(sorted(f + num for f in fam)))




def _answer_ident(q, L, ctx, depth, t):
    from consumer_extract import answer
    idm = re.findall(r"\b[A-Za-z]\d{1,4}[A-Za-z0-9]*\b", q)
    if idm and ctx.get("spans"):
        want = {re.sub(r"^([A-Za-z])0+(?=\d)", r"\1", i).lower()
                for i in idm}
        first = None      # first span with any heading for the ident
        titled = None     # first span whose heading carries a title
        # (a hub page lists every id: its FIRST ident heading is some
        # other rule, so every heading in every span must be checked;
        # a bare "{#anchor}" stub points at a definition elsewhere and
        # loses to the span whose heading names the rule)
        for a, b, hdr in ctx["spans"]:
            tx = ctx["doc"][a:b].decode("latin-1")
            for hm in re.finditer(
                    r"^#{1,6}\s+([A-Z]\d{1,4})\s*[:\-]?\s*(.*)$",
                    tx, re.M):
                key = re.sub(r"^([A-Za-z])0+(?=\d)", r"\1",
                             hm.group(1)).lower()
                if key not in want:
                    continue
                if first is None:
                    first = (hdr, tx)
                if titled is None:
                    title = hm.group(2).strip()
                    if title != "" and not title.startswith("{"):
                        titled = (hdr, tx)
            if titled is not None:
                break
        if (titled or first) is not None:
            # the named rule IS the subject: hand it to the what-is
            # machinery, which renders the definition extract (renames
            # and dispositions included) instead of a bare file name
            return answer("what is %s" % idm[0], L, ctx, depth=depth)
    return None


def _answer_doc(q, L, ctx):
    topic = " ".join(w for w in re.findall(r"[a-z]+", q.lower()) if w not in FILLER)
    spans = ranked_spans(topic, L, ctx, k=20)
    if not spans:
        return ("abstain", "no document retrieved", None)
    # code navigation: a question naming an identifier ("which file
    # implements compile_data") is answered by the span that DEFINES it
    # - "def compile_data(" / "class Foo:" - not by usage sites, which
    # mention the name more often and win plain retrieval. Fires only
    # when a definition exists among the retrieved spans: prose
    # archives define nothing, so document corpora keep their ranking.
    ids_ = [w for w in re.findall(r"[a-z_][a-z0-9_]{3,}", q.lower())
            if w not in FILLER]
    # an underscored identifier is a code symbol: the span that DEFINES
    # it is the answer wherever retrieval ranks it - usage sites mention
    # the symbol more often and win plain retrieval (measured:
    # score_text answered by a helper that imports it). Prose archives
    # contain no "def x(" lines, so document corpora never enter here.
    for w in [x for x in ids_ if "_" in x]:
        # Rust organ: definition lookup over the persistent archive
        # (exact candidates first, full scan fallback) instead of
        # decoding every Python span in memory.
        _rust = ctx.get("rust") if isinstance(ctx, dict) else None
        if _rust is not None:
            try:
                _fd = _rust.find_definition(w)
            except Exception as exc:
                # A failed organ is not an absence: name it and abstain
                # instead of answering from a span that merely shares words.
                return ("abstain", "organ error for %s: %s: %s"
                        % (w, type(exc).__name__, exc), None)
            if _fd:
                _fname = (ctx.get("rust_filemap") or {}).get(_fd["doc_id"], _fd["doc_id"])
                _text = "### %s (text)\n" % _fname + _fd["text"]
                return ("answer", _fname, (_text, _fname))
            # Nothing defines the name. When the archive does not contain the
            # identifier at all, the honest answer is an abstention: a
            # topical span that shares words is not an implementation.
            try:
                _present = _rust.has_terms(w)
            except Exception:
                _present = None     # cannot prove absence: keep the old path
            if _present is False:
                return ("abstain",
                        "no definition for %s in the archive" % w, None)
        pat = re.compile(r"\b(?:def|class) %s\b" % re.escape(w))
        for a, b, hdr in ctx["spans"]:
            tx = ctx["doc"][a:b].decode("latin-1").lower()
            if pat.search(tx):
                return ("answer", hdr, (ctx["doc"][a:b].decode("latin-1"), hdr))
    def _defines(s):
        tx = s[0].lower()
        return sum(1 for w in ids_
                   if re.search(r"\b(?:def|class) %s\b" % re.escape(w), tx))
    if ids_ and any(_defines(s) for s in spans):
        spans = [t[2] for t in sorted(
            ((-_defines(s), i, s) for i, s in enumerate(spans)),
            key=lambda t: (t[0], t[1]))]
        return ("answer", spans[0][1], spans[0])
    # navigation: when a retrieved document's own filename carries the
    # question's topic, it IS the target. Measured on big repos: an
    # inventory page that mentions every title (docs-inventory.md) or a
    # compiled corpus (llms-full.txt) outranks threat-model.md itself on
    # "which file talks about the threat model" - retrieval scores text
    # strength, not file identity. Only reorders when a name matches;
    # questions whose answer is not the eponymous file keep their ranking.
    tstems = {w[:5] for w in topic.split() if len(w) > 3}
    # Eponymous document: when the question's content words name exactly one
    # file in the archive, that file is the subject, not whichever section
    # repeated the words most often.  This is a general navigation rule for
    # manuals and repository docs (e.g. "What is Fire Rates?" ->
    # reports/fire-rates.md), and stays inert when the name is ambiguous.
    try:
        filemap = ctx.get("rust_filemap") or {}
        owners = [fn for fn in filemap.values()
                  if tstems and all(st in str(fn).lower() for st in tstems)]
        if len(owners) == 1:
            owner = owners[0]
            for a, b, hdr in ctx.get("spans") or []:
                if hdr == owner:
                    tx = ctx["doc"][a:b].decode("latin-1", "replace")
                    return ("answer", owner, (tx, owner))
    except Exception:
        pass
    def _hdr_hits(s):
        hdr = (s[1] or "").lower()
        # Prefer the file that owns the name: a section heading copied on
        # many pages (e.g. "Fire Rates") should not tie an eponymous file
        # whose path itself names the topic.  Score filename matches above
        # section-title matches; ties keep retrieval order.
        filepart = hdr.split(" > ", 1)[0]
        return (2 * sum(1 for st in tstems if st in filepart)
                + sum(1 for st in tstems if st in hdr))
    if any(_hdr_hits(s) for s in spans):
        spans = [t[2] for t in sorted(
            ((-_hdr_hits(s), i, s) for i, s in enumerate(spans)),
            key=lambda t: (t[0], t[1]))]
    return ("answer", spans[0][1], spans[0])


def _answer_diagram(q, L, ctx, depth, stems, spans):
    return diagram_answer(q, L, ctx)


def _answer_verify(q, ctx, depth, stems, spans):
    body = q.split(":", 1)[1] if ":" in q else q
    # "is it true that X" hands over only X as the claim - the lead-in is
    # question syntax, never archive text (measured: four repo verifies
    # matched nothing while their claims sat verbatim in the files)
    body = re.sub(r"^\s*is it true\s+(?:that\s+)?", "", body, flags=re.I)
    claims = [c.strip(" .?") for c in re.split(r",\s*or\s*|\s+or\s+", body) if c.strip(" .?")]
    text = " ".join(tx for tx, _ in spans)
    norm = " ".join(text.lower().split())
    supported = [c for c in claims if " ".join(c.lower().split()) in norm]
    if len(supported) == 1:
        return ("answer", supported[0], spans[0])
    if len(supported) > 1:
        return ("conflict", "both supported", spans[:2])
    return ("abstain", "neither claim found verbatim", None)


def _answer_diff(q, ctx, depth, stems, spans):
    if not stems:
        return ("abstain", "no anchor term", None)
    # spans can carry bytes slices of a VirtualDoc archive; the rest of
    # this function (body_of, numbers_in, the doc.find probes) reads text
    def _text(tx):
        return bytes(tx).decode("latin-1") if isinstance(
            tx, (bytes, bytearray, memoryview)) else tx
    cand = [(_text(tx), hdr) for tx, hdr in spans
            if anchor_positions(tx, stems)]
    if len(cand) < 2:
        # A version pair can fall outside the fused top-k purely by
        # tile-boundary dilution (both versions in one tile, ranked
        # by their neighbours). A diff needs every anchored section,
        # so widen to the whole archive before giving up.
        doc = ctx["doc"]
        if isinstance(doc, (bytes, bytearray)):
            doc = doc.decode("latin-1")
        have = {tx[:64] for tx, _ in cand}
        for s0, s1, hdr in ctx["spans"]:
            tx = _text(doc[s0:s1])
            if tx[:64] not in have and anchor_positions(tx, stems):
                cand.append((tx, hdr))
    if len(cand) < 2:
        return ("abstain", "a diff needs two versions, found %d" % len(cand), None)
    (a, ha), (b, hb) = cand[0], cand[1]
    # Arrow direction: the EARLIER note in the document is read as the earlier version.
    # Retrieval rank says nothing about version order, document position does.
    doc = ctx["doc"]
    ao = doc.find(a[:64].encode("latin-1", "ignore"))
    bo = doc.find(b[:64].encode("latin-1", "ignore"))
    if ao > bo:  # -1 (not found) sorts first and is harmless: both unknown -> no swap
        (a, ha), (b, hb) = (b, hb), (a, ha)
    na, nb = numbers_in(body_of(a)), numbers_in(body_of(b))
    if not na or not nb:
        return ("abstain", "no numbers to compare", None)
    if len(na) != len(nb):
        return ("abstain", "versions differ in shape (%d vs %d numbers)" % (len(na), len(nb)),
                (a, ha))
    changed = []
    for (va, ca), (vb, cb) in zip(na, nb):
        if va != vb:
            changed.append("%d -> %d %s" % (va, vb, cb) if cb else "%d -> %d" % (va, vb))
    if not changed:
        return ("abstain", "no numeric changes between the versions", None)
    return ("answer", "; ".join(changed), (a, ha))


def _answer_date(q, ctx, depth, stems, spans):
    if not stems:
        return ("abstain", "no anchor term", None)
    hits = []
    # The six-candidate bound belongs to the anchored spans, not to the raw
    # retrieval list: a long PDF ranks many of its own pages above a short
    # note, and slicing spans[:6] before the anchor filter let six unanchored
    # pages consume the whole budget (the dentist note was never read and the
    # branch abstained with "no date near anchor").
    # Rank spans by how many DIFFERENT anchors they carry: with 'when is
    # shard-03's rotation', every note carries 'rotation' but only one carries
    # 'shard-03', and collecting all their dates turned one answer into a
    # false conflict. Only the best-matching spans may contribute a date.
    anchored = []
    for tx, hdr in spans:
        body = body_of(tx)
        got = anchor_matches(body, stems)
        if got:
            anchored.append((body, got, hdr))
            if len(anchored) >= 12:
                break
    if anchored:
        best = max(len(g) for _, g, _ in anchored)
        anchored = [(b, g, h) for b, g, h in anchored if len(g) == best][:6]
    for body, got, hdr in anchored:
        pos = anchor_positions(body, got)
        # years are ambient in prose (copyright pages, prefaces) while a
        # dd/mm/yy is a self-contained token: the year fallback demands a
        # tighter anchor distance so a neighbouring sentence's year never
        # answers (measured 06/12/26: 'constant can reach 1823' answered
        # the previous sentence's 1987 at radius 140)
        ds = closest(body, DATE, pos) \
            or closest(body, YEARCTX, pos, radius=90)
        if ds:
            hits.append((sorted(set(ds)), near(body, TIME, pos), hdr))
    allv = sorted({d for ds, _, _ in hits for d in ds})
    if len(allv) > 1:
        return ("conflict", "two values on record: %s" % " and ".join(allv[:2]), spans[:2])
    if not allv:
        return ("abstain", "no date near anchor", None)
    tm = next((ts[0] for ds, ts, _ in hits if ts), "")
    return ("answer", allv[0] + ((" at " + tm) if tm else ""), spans[0])


def _answer_money(q, ctx, depth, stems, spans):
    if not stems:
        return ("abstain", "no anchor term", None)
    ranked = []
    for tx, hdr in spans[:12]:
        got = anchor_matches(tx, stems)
        if got:
            ranked.append((len(got), tx, got, hdr))
    ranked.sort(key=lambda x: -x[0])
    best = ranked[0][0] if ranked else 0
    for _n, tx, got, hdr in [r for r in ranked if r[0] == best][:6]:
        pos = anchor_positions(tx, got)
        if not pos:
            continue
        moneys = sorted(set(int(m.replace(",", "")) for m in near(tx, MONEY, pos)))
        if not moneys:
            continue
        if len(moneys) > 1:
            return ("abstain", "several amounts in %s" % hdr, (tx, hdr))
        return ("answer", "%d dollars" % moneys[0], (tx, hdr))
    return ("abstain", "no money near anchor", None)


def _answer_count(q, ctx, depth, stems, spans):
    """'How many times…' over the WHOLE archive, not the retrieved top-10:
    a count over a BM25 subset would silently undercount. Counts spans
    (sessions/documents) containing every stem; empty stems (bare
    'how many times in total') count spans containing any amount/dated
    fact is ill-defined, so abstain - aggregation needs a subject."""
    if not stems:
        return ("abstain", "no anchor term", None)
    # A quantity question ("how many days did it rain", "how many disciples
    # did he have") asks for a STATED number, not the number of mentions.
    # Read the whole archive for a sentence that states a number next to the
    # counted noun; the mention-count below stays for "how many times/how
    # often" questions where occurrences really are the answer.
    if not re.search(r"\b(?:how\s+many\s+times|how\s+often|number\s+of\s+times)\b",
                     q.lower()):
        stated = _stated_count_answer(q, ctx, stems, spans)
        if stated is not None:
            return stated
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    headers = ctx.get("rust_headers") if isinstance(ctx, dict) else None
    # The Rust scan counts the same spans over the same bytes (header line
    # included), so it replaces the Python loop when the daemon and the
    # exact headers are both available; otherwise the loop below stays.
    if rust is not None and headers is not None and hasattr(rust, "count_spans"):
        try:
            n = rust.count_spans(stems, headers, ctx.get("rust_doc_ids"))
        except Exception:
            n = None
        if n is not None:
            if not n:
                return ("abstain", "no mentions found near the topic", None)
            return ("answer", "%d mentions" % n, spans)
    doc = ctx["doc"]
    # Materialize once: a per-span slice of the virtual document is a daemon
    # round trip per section (12k on the live archive), and the count reads
    # every span anyway. Same bytes, same rule, one fetch.
    text = doc.decode("latin-1") if hasattr(doc, "decode") else doc
    n = 0
    for s0, s1, _hdr in ctx["spans"]:
        tx = text[s0:s1]
        have = {stem5(m.group(0)) for m in re.finditer(r"[A-Za-z]{2,}", tx)}
        if stems <= have:
            n += 1
    if not n:
        return ("abstain", "no mentions found near the topic", None)
    return ("answer", "%d mentions" % n, spans)


_COUNT_WORD_NUM = re.compile(
    r"(?<![\w.])(?:\d[\d,]*(?:\.\d+)?|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|dozen)(?![\w.])", re.I)


def _counted_words(q):
    """Content words naming the thing being counted in 'how many <X> ...'."""
    m = re.search(
        r"\bhow\s+many\s+(.+?)(?:\s+(?:did|do|does|have|has|had|are|is|"
        r"were|was|can|could|will|would|should|in|on|at|for|of|to|from|"
        r"since|by|this|last|past)\b|\?|$)", q.lower())
    if not m:
        return []
    words = [w for w in re.findall(r"[a-z][a-z'-]+", m.group(1))
             if w not in ("of", "and", "the", "a", "an", "total")]
    return words


def _stated_count_answer(q, ctx, stems, spans):
    """The sentence that states the number of the counted noun.

    Scans every archive section (a number can live far below the top-k hits,
    e.g. "his twelve disciples" in a 31k-verse corpus), requires the number
    to sit next to the counted noun, and prefers the candidate sharing the
    most other question words.  Returns None to keep the ordinary paths.
    """
    counted = _counted_words(q)
    if not counted:
        return None
    cstems = {stem5(w) for w in counted}
    if not cstems:
        return None
    qstems = set(stems or ())
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None
    best = None
    whole_low = whole.lower()
    for s0, s1, hdr in ctx.get("spans") or []:
        blob = whole[s0:s1]
        for m in _COUNT_WORD_NUM.finditer(blob):
            # Every counted noun must sit close after the number ("forty days
            # and forty nights" satisfies days+nights; "seven days ... forty
            # days and nights" must not borrow the later phrase).
            seg = blob[m.start():m.start() + 60]
            seg_low = seg.lower()
            if not all(re.search(
                    r"\b" + re.escape(w[:-1] if w.endswith("s") else w)
                    + r"s?\b", seg_low) for w in counted):
                continue
            a = blob.rfind("\n", 0, m.start())
            a = 0 if a < 0 else a + 1
            b = blob.find("\n", m.end())
            b = len(blob) if b < 0 else b
            sent = " ".join(blob[a:b].split())
            if len(sent) > 400:
                sent = sent[:400]
            # quote only number + counted phrase, not the rest of the verse
            ends = []
            for w in counted:
                wm = re.search(
                    r"\b" + re.escape(w[:-1] if w.endswith("s") else w)
                    + r"s?\b", seg_low)
                if wm:
                    ends.append(wm.end())
            phrase = seg[:max(ends)].strip(" ,;:\n")
            direct = bool(re.match(
                r"\s+" + re.escape(
                    (counted[0][:-1] if counted[0].endswith("s")
                     else counted[0])) + r"s?\b", seg[m.end() - m.start():]))
            supp = whole_low.count(phrase.lower())
            extra = len((qstems & {stem5(w) for w in
                                   re.findall(r"[A-Za-z]{2,}", sent)})
                        - cstems)
            score = (1 if direct else 0, supp, extra, -len(phrase))
            if best is None or score > best[0]:
                best = (score, phrase, sent, hdr)
    if best is None:
        return None
    _score, phrase, sent, hdr = best
    if not phrase or not re.search(r"[A-Za-z]", phrase):
        return None
    return ("answer", phrase, (sent, hdr))


def _answer_sum(q, ctx, depth, stems, spans):
    moneys = set()
    if not stems:
        # Bare aggregate ('how much did everyone pay in total'): no topic
        # noun by construction, so every amount in the retrieved spans is
        # the subject. The one-item plurality guard below still applies.
        for tx, hdr in spans:
            moneys.update(int(m.replace(",", ""))
                          for m in MONEY.findall(tx))
    else:
        for tx, hdr in spans:  # ALL retrieved docs: the second item can rank below the top 8
            pos = anchor_positions(tx, stems)
            if not pos:
                continue
            moneys.update(int(m.replace(",", "")) for m in near(tx, MONEY, pos))
    if not moneys:
        return ("abstain", "no amounts found near the topic", None)
    uq = sorted(moneys)
    # 'in total' implies plurality: a one-item total is more likely a missed document
    # (measured: distractor saturation kept the second note out of the top-10) than a
    # real total, and presenting a partial sum as the total is a confident, unverifiable
    # wrong answer. Refuse instead.
    if len(uq) == 1:
        return ("abstain", "only one item found for a total; aggregation may be incomplete", None)
    return ("answer", "%d dollars (sum of %s)" % (sum(uq), " + ".join(str(x) for x in uq)), spans)


def _answer_expire(q, ctx, depth, stems, spans):
    if not stems:
        return ("abstain", "no anchor term", None)
    for tx, hdr in spans[:6]:
        if not anchor_positions(tx, stems):
            continue
        dm, start = DUR.search(tx), DATE.search(tx)
        if dm and start:
            yrs = int(NUM.get(dm.group(1), dm.group(1)))
            d, mth, y = start.group(1).split("/")
            return ("answer", "%s/%s/%s" % (d, mth, "%02d" % (int(y) + yrs)), (tx, hdr))
        m2 = EXPIRY.search(tx)
        if m2:
            return ("answer", m2.group(1), (tx, hdr))
    return ("abstain", "no start date or stated expiry found", None)


def _answer_name(q, ctx, depth, stems, spans):
    if not stems:
        return ("abstain", "no name stated for the anchor", None)
    for tx, hdr in spans:
        if not anchor_positions(tx, stems):
            continue
        names = NAME.findall(tx)
        if names:
            return ("answer", names[0], (tx, hdr))
    return ("abstain", "no name stated for the anchor", None)


def _answer_whatis(q, ctx, depth, stems, spans):
    _cd = _creation_day_answer(q, ctx)
    if _cd is not None:
        return _cd
    _who = _who_early_answer(q, ctx)
    if _who is not None:
        return _who
    _ta = _doc_title_answer(q, ctx)
    if _ta is not None:
        return _ta
    toks = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9]{1,}", q)
            if w.lower() not in STOPQ and w.lower() not in STRIP]
    idents = [w for w in toks if any(c.isdigit() for c in w)]
    wstems = {stem5(w) for w in toks if not any(c.isdigit() for c in w)}
    d = ctx["doc"].decode("latin-1")
    # Eponymous document first: "What is Fire Rates?" names a file whose
    # path carries both content stems.  Retrieval otherwise prefers a
    # longer page that merely repeats the section title.
    try:
        filemap = ctx.get("rust_filemap") or {}
        owners = [fn for fn in filemap.values()
                  if wstems and all(st in str(fn).lower() for st in wstems)]
        if len(owners) == 1:
            owner = owners[0]
            for s0, s1, hdr in ctx.get("spans") or []:
                if hdr == owner:
                    tx = d[s0:s1]
                    return ("answer", tx.strip(), (tx, owner))
    except Exception:
        pass
    if idents:
        # h59 and h059 must resolve to the same rule: the archive pads
        # ids to fixed width, users don't - widen every ident to its
        # zero-padded and zero-stripped siblings
        want = set()
        for i in idents:
            low = i.lower()
            want.add(low)
            mv = re.match(r"^([a-z]+)(\d+)$", low)
            if mv:
                for dv in (mv.group(2).zfill(3), mv.group(2).zfill(2),
                           mv.group(2).lstrip("0")):
                    if dv:
                        want.add(mv.group(1) + dv)
        best = None
        mentions = []
        hist = None
        for s0, s1, hdr in ctx["spans"]:
            tx = d[s0:s1]
            if not any(w in tx.lower() for w in want):
                continue
            mentions.append(hdr)
            is_log = "changelog" in hdr.lower()
            lines = tx.split("\n")
            heads = [ln for ln in lines
                     if any(w in ln.lower() for w in want)
                     and ln.lstrip().startswith("#")
                     and not _file_header(ln)]
            strong = next((ln for ln in heads if title_beyond(ln, want)), None)
            # prose fallback: a complete sentence naming the term; tables,
            # comments, code and See-stubs never define anything (R110
            # lives only in a weights table row - a mention, not a
            # definition). A changelog is ALSO not a definition - it is a
            # temporal record ("R087 read a host list only, so ... never
            # was") - citing it for what a thing IS misdates the
            # statement. Its sentences are kept separately and answered
            # as framed history when nothing defines the term.
            prose = None
            if not heads and not is_log:
                prose = ident_sentence(tx, want)
            if is_log and hist is None:
                hs = ident_sentence(tx, want)
                if hs:
                    hist = (hdr, hs)
            # strong definition heading > bare heading (stub) > prose
            # sentence; document order breaks ties
            ln = strong or (heads[0] if heads else prose)
            key = (0 if strong else 1 if heads else 2, s0)
            if ln is not None and (best is None or key < best[0]):
                best = (key, tx, hdr, ln)
        if best is None:
            # the term has no definition page, but the archive may still
            # record what happened to it: a rename row in an Old->New
            # mapping table (R110 -> H059) or a prose disposition
            # sentence ("removed", "retired", "reserved"...)
            disp = disposition_answer(d, ctx, want, idents)
            if disp:
                dval, dsp, dcta = disp
                if dcta and defined_in(d, ctx, dcta.lower()):
                    dval += " Want to know about **%s**?" % dcta
                return ("answer", dval, dsp)
            if mentions:
                if hist:
                    return ("answer",
                            "%s is not defined in the archive. *%s* records: %s"
                            % (", ".join(idents), hist[0], hist[1]),
                            (None, hist[0]))
                return ("abstain",
                        "%s is mentioned (%s) but never defined in the archive"
                        % (", ".join(idents), ", ".join(mentions[:3])), None)
            return ("abstain", "subject not in archive: %s" % ", ".join(idents), None)
        _, tx, hdr, ln = best
        para = whatis_text(tx, ln, hdr, depth=depth)
        # multi-source answer: one explanatory sentence from up to two
        # OTHER files that mention the term, then the co-occurring
        # identifier from the primary section as the connected topic with
        # multi-source answer, woven into one paragraph: one explanatory
        # sentence from up to two OTHER files that mention the term ("the
        # changelog adds: ..."), then the co-occurring identifier from the
        # primary section as a connected topic the user can follow up on
        extras, seenx = [], set()
        for s0b, s1b, hdr2 in ctx["spans"]:
            if len(extras) >= (4 if depth else 2) or hdr2 == hdr:
                continue
            if "changelog" in hdr2.lower():
                # a changelog is a temporal record ("Q11 now also covers
                # ...", "used to carry only ..."), not a definitional
                # source: citing it for what a thing IS misdates the
                # statement and reads as a wrong citation
                continue
            tx2 = d[s0b:s1b]
            if not any(w in tx2.lower() for w in want):
                continue
            s = ident_sentence(tx2, want)
            if s and not extra_ok(s):
                continue          # fragments and id-lists cite nothing
            k = (s or "")[:40].lower()
            if s and k not in para.lower() and k not in seenx:
                seenx.add(k)
                extras.append((hdr2, s))
        val = para
        for hdr2, s in extras:
            val += "\n- From *%s*: %s" % (hdr2, s)
        if ln.lstrip().startswith("#"):
            cnt = {}
            # capital-letter ids only: lowercase "v1" in "v1.2" is a
            # version token, not a term anyone can ask about
            for w in re.findall(r"\b[A-Z]\d{1,}\b",
                                "\n".join(_whatis_section(tx, ln))):
                if w.lower() not in want:
                    cnt[w] = cnt.get(w, 0) + 1
            # the ask-back must not dead-end: only point at terms that are
            # themselves defined somewhere in the archive
            for cand, _n in sorted(cnt.items(), key=lambda kv: -kv[1]):
                if defined_in(d, ctx, cand):
                    val += "\n\nWant to know about **%s**?" % cand
                    break
        return ("answer", val.strip(), (tx, hdr))
    # A definition of one command must never answer with another command that
    # merely appears near it: "cat" matched `horse | dog | cat)` in a case
    # example while the manual's own `cat` entry says nothing it can quote.
    # When the best retrieved span is a code fragment and the term has no
    # defining sentence, abstain by name instead of quoting the fragment.
    _first = spans[0] if spans else None
    _tx0 = _first[0] if isinstance(_first, tuple) and _first else (
        _first if isinstance(_first, str) else "")
    _pos0 = anchor_positions(_tx0, wstems) if _tx0 else []
    _probe = best_line(_tx0, _pos0) if _pos0 else ""
    if not depth and _probe and _code_fragment(_probe) \
            and not _defines_sentence(_tx0, _probe, wstems):
        return ("abstain", "no defining line found for the subject", None)
    # word anchors only: a heading anchor line is a definition, so the first
    # retrieved span carrying one wins; otherwise the first anchor line.
    # A TOC line never wins while a prose anchor exists.
    def _matched_stems(line, stems):
        return {token_stem(m.group(0))
                for m in re.finditer(r"[A-Za-z][A-Za-z0-9']*", line)
                if token_stem(m.group(0)) in stems}

    # Score every candidate line across all retrieved spans by how much of
    # the question it covers (rarer question words weigh more), preferring
    # declarative statements over echoed questions.  A Bible verse "Art thou
    # the first man that was born?" must not beat "The first man Adam was
    # made a living soul"; the old first-span-wins scan did exactly that.
    covered = []
    df = {}
    for tx, hdr in spans[:20]:
        for ln in tx.split("\n"):
            st = _matched_stems(ln, wstems)
            if not st:
                continue
            covered.append((tx, hdr, ln, st))
            for s in st:
                df[s] = df.get(s, 0) + 1
    if covered:
        qseq = [token_stem(w) for w in subject_words(q)]
        qpairs = list(zip(qseq, qseq[1:]))
        def _line_rank(item):
            tx, hdr, ln, st = item
            weight = sum(1.0 / max(1, df.get(s, 1)) for s in st)
            lseq = [token_stem(m.group(0)) for m in
                    re.finditer(r"[A-Za-z][A-Za-z0-9']*", ln)]
            adj = sum(1 for a, b in qpairs
                      if any(lseq[i] == a and lseq[i + 1] == b
                             for i in range(len(lseq) - 1)))
            interrogative = bool(ln.strip().endswith("?") or
                                 re.match(r"\s*(?:who|what|when|where|why|"
                                          r"how|art thou|wilt thou|shall)\b",
                                          ln, re.I))
            return (len(st), weight + 0.25 * adj, 0 if interrogative else 1,
                    1 if ln.lstrip().startswith("#") else 0)
        best = max(covered, key=_line_rank)
        tx, hdr, ln, _st = best
        if not _toc_line(ln):
            return ("answer", whatis_text(tx, ln, hdr, depth=depth),
                    (tx, hdr))
    pick = None
    toc_pick = None
    for tx, hdr in spans[:6]:
        # rank lines by which anchors they carry, not by first position: in a
        # whole long document the first line matching ANY anchor is usually
        # about a different subject than the one asked (measured: project B
        # answered with project A's sentence once the budget stopped windowing)
        ln = best_anchor_line(tx, wstems)
        if ln is None:
            continue
        if _toc_line(ln):
            if toc_pick is None:
                toc_pick = (tx, hdr, ln)
            continue
        if pick is None:
            pick = (tx, hdr, ln)
        if ln.lstrip().startswith("#"):
            pick = (tx, hdr, ln)
            break
    pick = pick or toc_pick
    if pick is None:
        for s0, s1, hdr in ctx["spans"]:
            tx = d[s0:s1]
            ln = best_anchor_line(tx, wstems)
            if ln is not None:
                pick = (tx, hdr, ln)
                break
    if pick is None:
        hint = _known_ids_hint(q, d, ctx["spans"])
        return ("abstain", "no defining line found for the subject"
                + (" - %s" % hint if hint else ""), None)
    tx, hdr, ln = pick
    return ("answer", whatis_text(tx, ln, hdr, depth=depth), (tx, hdr))


def _answer_list(q, ctx, depth):
    lst = q_list(q)
    if lst is None:
        return None
    letter, subj, explain, count = lst
    if depth:
        # a depth follow-up on a list asks for the explained form
        explain, count = True, False
    doc = ctx["doc"].decode("latin-1")
    found, seen = [], set()
    for s0, s1, hdr in ctx["spans"]:
        for ln in doc[s0:s1].split("\n"):
            st = ln.strip()
            if not st.startswith("#") or _file_header(st):
                continue
            hm = re.match(r"^#{1,6}\s+([A-Z]\d{1,4})\s*[:\-]?\s*(.+)$", st)
            if not hm or hm.group(1) in seen:
                continue
            ttl = re.sub(r"\s*\{#[^}]*\}", "", hm.group(2)).strip()
            if not ttl:
                continue    # a bare anchor stub ("R001 {#r001}") points
                            # at the definition elsewhere - it is not one
            if ttl.lower().startswith(("and ", "or ", "vs ", "why ")):
                continue    # a discussion heading ("R001 and R002: why...")
                            # talks about ids, it does not define them
            if letter and not hm.group(1).startswith(letter):
                continue
            seen.add(hm.group(1))
            found.append((hm.group(1), ttl, hdr))
    if not found:
        return ("abstain",
                "no %s ids are defined in the archive"
                % ((letter + "-series") if letter else "such"), None)
    found.sort(key=lambda f: (f[0][0], int(re.sub(r"\D", "", f[0]) or 0)))
    noun = _kind_noun(subj)
    head = ("%s-series %s (%d defined)" % (letter, noun, len(found))
            if letter else "All defined %s (%d)" % (noun, len(found)))
    if count:
        return ("answer", "**%s**" % head, None)
    if explain:
        # each id gets its definition paragraph, not a bare title
        cap = 30
        items = []
        for rid, ttl, hdr in found[:cap]:
            sec, _sh = _section_text(doc, ctx["spans"], rid)
            prose = _explain_prose(sec) if sec else ""
            if prose:
                items.append("- **%s: %s** — %s" % (rid, ttl, prose))
            else:
                items.append("- **%s**: %s" % (rid, ttl))
        body = "\n".join(items)
    else:
        cap = 60
        body = "\n".join("- **%s**: %s" % (rid, ttl) for rid, ttl, _ in found[:cap])
    if len(found) > cap:
        body += "\n\n*...and %d more*" % (len(found) - cap)
    files = []
    for _r, _t, h in found:
        if h not in files:
            files.append(h)
    if len(files) > 1:
        body += "\n\n*defined in %s*" % ", ".join(files[:6])
    return ("answer", "**%s**\n\n%s" % (head, body), None)


# ---------- archive-first definitions ----------
# "what is bash?" is a definition request, not a code request. The manual
# that was ingested to answer it has a section literally named "What is
# Bash?", but retrieval cannot find it: the whole HTML manual is one Rust
# section, so every hit returns the document head, and BM25 scores the
# subject word equally on every page. The definition is found by the one
# signal retrieval ignores - the heading that names the subject - and the
# prose under that heading is quoted with its section cited.
_DEFN_SHAPE_RE = re.compile(
    r"^\s*(?:(?:what|who)\s+(?:is|are|was|were)|what\s+(?:does|do|did)|"
    r"define)\b", re.I)
_DEFN_SUBJECT_RE = re.compile(
    r"^\s*(?:(?:what|who)\s+(?:is|are|was|were)|define)\s+"
    r"(?:the\s+|a\s+|an\s+)?(.+?)\s*\??\s*$", re.I)
_DEFN_DO_RE = re.compile(
    r"^\s*what\s+(?:does|do|did)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s+do\s*\??\s*$",
    re.I)
_DEFN_STOP = {
    "what", "who", "is", "are", "was", "were", "does", "do", "did", "the",
    "a", "an", "of", "for", "me", "my", "our", "please", "tell", "about",
    "define", "in", "on", "to", "and", "or", "it", "this", "that", "you",
}
_DEFN_HTML_H = re.compile(r"<h([1-6])[^>]*>(.*?)</h\1>", re.S | re.I)
_DEFN_MD_H = re.compile(r"(?m)^(#{1,6})[ \t]+(.+)$")
_DEFN_TAG = re.compile(r"<[^>]+>")
_DEFN_NAV = re.compile(
    r"^\s*(?:Next|Previous|Up):\s|^\s*\[(?:Contents|Index)\]|"
    r"^\s*\[[^\]]*\]\s*$|^\s*¶\s*$")
_DEFN_SKIP = re.compile(
    r"^\s*(?:\$|>|\||<|#!|<!--|-->|\{|\})")


def _defn_words(s):
    return {w for w in re.findall(r"[a-z0-9]{3,}", (s or "").lower())
            if w not in _DEFN_STOP}


def _defn_heading_text(s):
    s = _html_mod.unescape(_DEFN_TAG.sub(" ", s or ""))
    return " ".join(s.replace("¶", " ").split()).strip(" .")


def _defn_headings(blob):
    """[(offset, level, heading text, end offset)] for HTML and Markdown."""
    out = []
    for m in _DEFN_HTML_H.finditer(blob):
        t = _defn_heading_text(m.group(2))
        if t:
            out.append((m.start(), int(m.group(1)), t, m.end()))
    for m in _DEFN_MD_H.finditer(blob):
        t = _defn_heading_text(m.group(2))
        if t and not _file_header(t):
            out.append((m.start(), len(m.group(1)), t, m.end()))
    out.sort(key=lambda h: h[0])
    return out


def _defn_subject(q):
    m = (_DEFN_DO_RE.match(q) or _DEFN_SUBJECT_RE.match(q))
    return m.group(1).strip(" .?!") if m else None


def _defn_score(q, name, lvl):
    """Rank one heading against the question, or None when it does not fit.

    A heading qualifies only when every content word in it is a word the
    person asked about: "What is Bash?" qualifies for "what is bash?" while
    "Bash Builtins" does not, because the asker never said builtins. That
    one rule keeps a manual's dozens of Bash headings from hijacking the
    question. Ties prefer a heading shaped as a definition, then an exact
    subject match, then the shallower level.
    """
    subj = _defn_subject(q)
    qw, sw = _defn_words(q), _defn_words(subj or "")
    nw = _defn_words(name)
    if not nw or not nw <= qw or not (nw & sw):
        return None
    return (len(nw),
            2 if re.match(r"what\s+(?:is|are)\b", name.lower()) else 0,
            1 if name.lower().strip(" .?!") == subj.lower().strip(" .?!") else 0,
            -lvl)


def _defn_scan(ctx, q):
    """The best matching heading, scanning chunks until a strong one.

    A strong heading (definition-shaped or the exact subject) ends the
    scan, so an archive is read only as far as the answer needs; the
    VirtualDoc hands out one chunk at a time instead of materializing
    the whole corpus.
    """
    if _defn_subject(q) is None:
        return None
    doc = ctx["doc"]
    spans = ctx.get("spans") or [(0, len(doc), "")]
    best = None
    for s0, s1, fname in spans:
        try:
            blob = doc[s0:s1].decode("latin-1", "replace")
        except Exception:
            continue
        for pos, lvl, name, h_end in _defn_headings(blob):
            score = _defn_score(q, name, lvl)
            if score is None:
                continue
            cand = (score, name, pos + s0, lvl, h_end + s0, fname)
            if best is None or score > best[0]:
                best = cand
        if best is not None and (best[0][1] or best[0][2]):
            break
    return best


def _defn_body(ctx, pos, lvl, end, limit=6000):
    """The prose under a heading, up to the next heading at its level."""
    doc = ctx["doc"]
    stop = min(len(doc), end + limit)
    try:
        blob = doc[end:stop].decode("latin-1", "replace")
    except Exception:
        return ""
    cut = None
    for p2, l2, _n, _e in _defn_headings(blob):
        if l2 <= lvl:
            cut = p2
            break
    if cut is not None:
        blob = blob[:cut]
    blob = re.sub(r"<pre\b.*?</pre>", " ", blob, flags=re.S | re.I)
    blob = re.sub(r"<(?:style|script)\b.*?</(?:style|script)>", " ", blob,
                  flags=re.S | re.I)
    blob = _html_mod.unescape(_DEFN_TAG.sub("\n", blob))
    lines = []
    for ln in blob.splitlines():
        ln = " ".join(ln.split())
        if not ln or _DEFN_NAV.search(ln) or _DEFN_SKIP.search(ln):
            continue
        if re.match(r"^### .*\((?:text|code)\)$", ln):
            continue
        lines.append(ln)
    return " ".join(lines)


def definition_subject(q):
    """The term a definition question asks about, or None.

    Cheap shape check for callers that must decide whether consulting the
    archive is worth it at all.
    """
    if not q or not _DEFN_SHAPE_RE.match(q):
        return None
    return _defn_subject(q)


def _title_key(text):
    """Normalized document-title key for an exact title lookup.

    Strips leading list numbering ("8. "), folds "&" to "and", drops
    punctuation and case so a question that names a document's own H1 title
    reaches that document before any section-heading match.
    """
    s = str(text or "").strip().lower()
    s = re.sub(r"^\s*\d+[.)]\s*", "", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def _doc_title_index(ctx):
    """{normalized H1 title: [filename, ...]} over the archive's documents.

    The section chain already carries each document's top-level heading
    (``file > H1 > H2``); using it works for frontmatter-heavy Markdown
    where the literal ``#`` line lives inside a preamble section.
    """
    doc = ctx.get("doc")
    if doc is None:
        return {}
    out = {}
    seen_files = set()
    for s in ctx.get("sections") or []:
        f = s.get("file")
        if not f or f in seen_files:
            continue
        title = (s.get("section") or "").split(" > ")[0].strip()
        if not title:
            # a preamble section can still hold the H1 line itself
            try:
                blob = doc[s.get("start", 0):s.get("end", 0)].decode(
                    "latin-1", "replace")
                m = re.search(r"(?m)^#\s+(.+?)\s*$", blob)
                title = m.group(1).strip() if m else ""
            except Exception:
                title = ""
        if title:
            seen_files.add(f)
            out.setdefault(_title_key(title), []).append(f)
    return out


def _doc_title_answer(q, ctx):
    """Answer a document-title question from that document itself."""
    subj = _defn_subject(q)
    if not subj:
        m = re.match(r"^\s*(?:what\s+is|what\s+are|explain|describe|"
                     r"tell\s+me\s+about)\s+(.+?)\s*\??\s*$", q, re.I)
        subj = m.group(1) if m else ""
    key = _title_key(subj)
    if not key:
        return None
    idx = _doc_title_index(ctx)
    files = idx.get(key)
    if not files:
        return None
    owner = files[0]
    doc = ctx["doc"]
    for s0, s1, hdr in ctx.get("spans") or []:
        if hdr == owner:
            tx = doc[s0:s1].decode("latin-1", "replace").strip()
            if tx:
                return ("answer", tx[:1600], (hdr, hdr))
    return None


_ORDINAL_COLLECTION = re.compile(
    r"^\s*(?:what|which)\s+(?:is|was|are|were)\s+the\s+"
    r"(first|second|third|fourth|fifth|sixth|last|final|1st|2nd|3rd|4th|"
    r"5th|6th)\s+([a-z][a-z ]{1,30}?)\s+(?:of|in)\s+(?:the\s+)?(.+?)\s*\??\s*$",
    re.I)
_ORDINAL_INDEX = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2,
                  "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4,
                  "sixth": 5, "6th": 5, "last": -1, "final": -1}

_DAY_WORD = (r"(first|second|third|fourth|fifth|sixth|seventh|1st|2nd|3rd|"
             r"4th|5th|6th|7th)")


def _chapter_sections(ctx, file, chapter_prefix):
    """Ordered [(section, start, end)] of one chapter of a document."""
    out = []
    for s in ctx.get("sections") or []:
        if s.get("file") != file:
            continue
        chain = [p.strip() for p in (s.get("section") or "").split(" > ")
                 if p.strip()]
        if len(chain) >= 3 and " > ".join(chain[:-1]) == chapter_prefix:
            out.append((s, s.get("start", 0), s.get("end", 0)))
    return out


def _section_of(ctx, pos, file):
    for s in ctx.get("sections") or []:
        if s.get("file") == file and s.get("start", 0) <= pos < s.get("end", 0):
            return s
    return None


def _creation_day_answer(q, ctx):
    """A 'what did X create on the Nth day' / 'on what day did X create Y'
    question answered inside the chapter that names that day.

    Creation narratives put the act and its day marker in different
    sentences of one chapter.  The chapter is the evidence scope; the act
    sentence is quoted, never invented.
    """
    low = q.lower()
    if not re.search(r"\b(?:create|created|creates|make|made|formed|form)\b",
                     low) or "day" not in low:
        return None
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None
    day_re = re.compile(r"\b(?:the\s+)?" + _DAY_WORD + r"\s+day\b", re.I)
    act_re = re.compile(r"\b(?:create[ds]?|made|make|formed|form|"
                        r"let there be|bring forth|brought forth)\b", re.I)
    m = re.search(r"\bon\s+(?:the\s+)?" + _DAY_WORD + r"\s+day\b", low)
    if m:
        # "what did X create on the Nth day?" -> action line before the
        # day marker in the same chapter.
        day_phrase = m.group(0)
        for s0, s1, hdr in ctx.get("spans") or []:
            blob = whole[s0:s1]
            dm = re.search(r"\b" + _DAY_WORD + r"\s+day\b", blob, re.I)
            if not dm or dm.group(1).lower() != m.group(1).lower():
                continue
            sec = _section_of(ctx, s0, hdr)
            if sec is None:
                continue
            chain = [p.strip() for p in (sec.get("section") or "").split(" > ")
                     if p.strip()]
            if len(chain) < 3:
                continue
            chapter = " > ".join(chain[:-1])
            secs = _chapter_sections(ctx, hdr, chapter)
            best = None
            for s2, a, b in secs:
                tx = whole[a:b]
                if not act_re.search(tx):
                    continue
                if "god" not in tx.lower() and "lord" not in tx.lower():
                    continue
                if re.search(r"\b(?:evening and the morning|the\s+"
                             + _DAY_WORD + r"\s+day)\b", tx, re.I):
                    continue
                # the nearest act sentence before the marker wins
                if a < s0 and (best is None or a > best[0]):
                    best = (a, tx, s2)
            if best is not None:
                line = best[1].strip().split("\n", 1)[-1].strip()
                latest = ""
                for ln in best[1].split("\n"):
                    if act_re.search(ln) and not ln.strip().startswith("#"):
                        latest = ln.strip()
                return ("answer", latest or line, (best[1], hdr))
        return None
    # "On what day did X create Y?" -> find the act line, then the next day
    # marker in the same chapter.
    words = [w for w in re.findall(r"[a-z]{3,}", low)
             if w not in {"what", "which", "when", "did", "does", "do", "the",
                          "create", "created", "make", "made", "formed"}]
    if not words:
        return None
    obj = words[-1]
    for s0, s1, hdr in ctx.get("spans") or []:
        blob = whole[s0:s1]
        if obj not in blob.lower() or not act_re.search(blob):
            continue
        sec = _section_of(ctx, s0, hdr)
        if sec is None:
            continue
        chain = [p.strip() for p in (sec.get("section") or "").split(" > ")
                 if p.strip()]
        if len(chain) < 3:
            continue
        chapter = " > ".join(chain[:-1])
        secs = _chapter_sections(ctx, hdr, chapter)
        for s2, a, b in secs:
            if a < s1:
                continue
            dm = re.search(r"\b" + _DAY_WORD + r"\s+day\b", whole[a:b], re.I)
            if dm:
                return ("answer", dm.group(0).strip(), (whole[a:b], hdr))
    return None


_ACTION_SYNONYMS = {
    "kill": r"\b(?:kill\w*|slay|slew|slain|smote|smite|smitten|"
            r"slaughter\w*)\b",
    "slay": r"\b(?:slay|slew|slain|smote|smite|smitten|kill\w*)\b",
    "create": r"\b(?:creat\w*|made|make|form\w*|built|build)\b",
    "make": r"\b(?:made|make|creat\w*|form\w*|built|build)\b",
    "betray": r"\b(?:betray\w*|deliver\w*)\b",
    "swallow": r"\b(?:swallow\w*)\b",
    "lead": r"\b(?:led|lead|brought|bring|guided)\b",
    "write": r"\b(?:wrote|write|written|penned)\b",
    "build": r"\b(?:built|build|made|constructed|founded)\b",
    "invent": r"\b(?:invent\w*|created|made|devised)\b",
    "discover": r"\b(?:discover\w*|found|identified)\b",
}
_NAME_STOP = {"god", "lord", "jesus", "christ", "king", "father", "son",
              "the", "and", "but", "for", "now", "then", "when", "who",
              "what", "where", "how", "why", "israel", "egypt", "pharaoh",
              "these", "this", "those", "there", "thus", "therefore",
              "behold", "so", "yet", "also", "moreover", "wherefore",
              "which", "whom", "whose", "it", "he", "she", "they", "we",
              "ye", "thou", "thee", "thy", "thine", "our", "your", "his",
              "her", "their", "my", "mine", "all", "every", "one", "two",
              "three", "four", "five", "six", "seven", "these", "upon",
              "unto", "from", "with", "into", "over", "under", "after",
              "before", "against", "among", "through", "because", "if",
              "remember", "saying", "according", "notwithstanding", "though",
              "although", "surely", "children", "child", "men", "man",
              "woman", "women", "people", "earth", "heaven", "heavens",
              "sea", "land", "city", "house", "day", "days", "night",
              "morning", "evening", "year", "years", "month", "months",
              "time", "times", "thing", "things", "word", "words", "let",
              "give", "take", "bring", "make", "put", "set", "arise",
              "hear", "see", "look", "fear", "keep", "serve", "go", "come",
              "sons", "son", "daughter", "daughters", "brethren", "father",
              "mother", "wife", "husband", "king", "kings", "lord", "god",
              "have", "hath", "shalt", "shall", "will", "would", "can",
              "could", "may", "might", "must", "did", "does", "do", "art",
              "am", "verily", "woe", "jew", "jews", "gentile", "gentiles",
              "whosoever", "whatsoever", "neither", "either", "first", "last",
              "holy", "ghost", "spirit", "philistine", "philistines",
              "amorite", "amorites", "canaanite", "canaanites",
              "jebusite", "hittite", "gittite", "egyptian", "egyptians",
              "israelite", "israelites", "pharaoh", "sons", "brethren"}



_NAME_CAP = re.compile(r"\b[A-Z][a-z]{2,}\b")


def _chapter_runs(ctx):
    """Contiguous runs of verse sections inside one chapter.

    Long markdown documents may reset the heading stack at a chunk
    boundary, so a chapter can appear without its book prefix.  Grouping
    consecutive sections by the same parent prefix keeps each chapter
    separate even when printed chapter numbers repeat across books.
    """
    runs = []
    cur = None
    for s in ctx.get("sections") or []:
        f = s.get("file") or ""
        chain = [p.strip() for p in (s.get("section") or "").split(" > ")
                 if p.strip()]
        prefix = " > ".join(chain[:-1]) if len(chain) >= 2 else ""
        if not prefix:
            cur = None
            continue
        st, en = s.get("start", 0), s.get("end", 0)
        if cur is not None and cur[0] == f and cur[1] == prefix:
            if en > cur[3]:
                cur[3] = en
        else:
            cur = [f, prefix, st, en]
            runs.append(cur)
    return runs


def _verse_lines(text):
    for ln in (text or "").split("\n"):
        ln = " ".join(ln.split())
        if not ln or ln.startswith("#"):
            continue
        yield ln


def _person_names(line, extra_stop=()):
    stop = _NAME_STOP | set(extra_stop)
    return [w for w in _NAME_CAP.findall(line) if w.lower() not in stop]


def _flex_entity_rx(entity):
    words = [w for w in re.findall(r"[a-z0-9]+", entity.lower())
             if w not in ("the", "a", "an", "and", "of", "in", "out", "from",
                          "to", "by", "on", "at", "for")]
    if not words:
        return None
    parts = []
    for w in words:
        if len(w) > 3 and w.endswith("s"):
            parts.append(re.escape(w[:-1]) + r"s?")
        else:
            parts.append(re.escape(w))
    return re.compile(r"\b" + r"[^\n]{0,30}?\b".join(parts) + r"\b", re.I)


def _verb_regex(raw):
    if raw in _ACTION_SYNONYMS:
        return re.compile(_ACTION_SYNONYMS[raw], re.I), raw
    base = raw
    for suff in ("ed", "ing", "es", "d", "s"):
        if base.endswith(suff) and len(base) > len(suff) + 2:
            base = base[:-len(suff)]
            break
    for key in (base, base + "e", raw):
        if key in _ACTION_SYNONYMS:
            return re.compile(_ACTION_SYNONYMS[key], re.I), key
    stem = raw[:-1] if raw.endswith("s") else raw
    return (re.compile(r"\b" + re.escape(stem) + r"(?:s|es|ed|ing)?\b", re.I),
            base)


class _HitStr(str):
    """A str that carries exact archive provenance for the docs layer."""

    def __new__(cls, value, hit=None):
        obj = super().__new__(cls, value)
        obj.hit = hit or {}
        return obj


def _make_span(ctx, whole, hdr, start, end, display):
    rev = {}
    for did, fname in (ctx.get("rust_filemap") or {}).items():
        rev.setdefault(str(fname), did)
    sec = _section_of(ctx, start, hdr) or {}
    hit = {"doc_id": rev.get(hdr, hdr), "version": 1,
           "start": start, "end": end,
           "section": sec.get("section") or "",
           "text": display}
    return (_HitStr(whole[start:end], hit), hdr)


def _md_verse_blocks(whole):
    """[(book, chapter, ref, text, line_offset)] from markdown headings.

    Section tables can lose heading context at document chunk boundaries;
    the raw markdown still carries the book/chapter headings, so event
    questions use this index when it is available.
    """
    blocks = []
    lines = whole.split("\n")
    book = chapter = ""
    pos = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if re.match(r"^#{2,4}\s+\S+\s+\(text\)\s*$", s):
            # per-section file marker ("### bible.md (text)") is not a heading
            pos += len(ln) + 1
            i += 1
            continue
        if s.startswith("## ") and not s.startswith("###"):
            book = s[3:].strip()
            chapter = ""
            pos += len(ln) + 1
            i += 1
            continue
        if s.startswith("### ") and not s.startswith("####"):
            chapter = s[4:].strip()
            pos += len(ln) + 1
            i += 1
            continue
        if s.startswith("#### "):
            ref = s[5:].strip()
            start_line = pos
            j = i + 1
            parts = []
            while (j < len(lines) and lines[j].strip()
                   and not lines[j].lstrip().startswith("#")):
                parts.append(lines[j].strip())
                j += 1
            text = " ".join(" ".join(parts).split())
            for k in range(i, j):
                pos += len(lines[k]) + 1
            blocks.append((book, chapter, ref, text, start_line, pos))
            i = j
            continue
        pos += len(ln) + 1
        i += 1
    return blocks


def _who_early_answer(q, ctx):
    for fn in (_creation_day_answer, _who_relation_answer,
               _who_led_out_answer, _who_patient_answer,
               _who_first_superlative_answer, _who_action_answer):
        try:
            r = fn(q, ctx)
        except Exception:
            r = None
        if r is not None:
            return r
    return None


def _who_action_answer(q, ctx):
    """A 'Who <verb> <named entity>?' question answered inside the entity's
    chapter, where the actor and the act may sit in different verses.

    Returns the actor's name and the quoting line, or None when the shape is
    not an event question or the chapter carries no verb+name line.
    """
    m = re.match(r"^\s*who\s+(?:did\s+)?([a-z]+)\s+([A-Za-z][A-Za-z' ]{2,40})"
                 r"\s*\??\s*$", q or "", re.I)
    if not m:
        return None
    raw = m.group(1).lower()
    if raw in ("is", "was", "are", "were", "has", "had", "does", "do"):
        return None
    vrx, vkey = _verb_regex(raw)
    entity = m.group(2).strip()
    ent_rx = _flex_entity_rx(entity)
    if ent_rx is None:
        return None
    ent_words = set(re.findall(r"[a-z]+", entity.lower()))
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None
    best = None
    blocks = _md_verse_blocks(whole)
    groups = []
    if blocks:
        by_ch = {}
        for book, chap, ref, text, start, end in blocks:
            by_ch.setdefault((book, chap), []).append((ref, text, start, end))
        for (book, chap), items in by_ch.items():
            groups.append(("bible.md", chap, items,
                           " ".join(t for _r, t, _s, _e in items)))
    if not groups:
        for f, _prefix, st, en in _chapter_runs(ctx):
            text = whole[st:en]
            items = [("", t, st, st + len(t)) for t in _verse_lines(text)]
            groups.append((f, _prefix, items, text))
    for _f, _label, items, _chapter_text in groups:
        ms = ent_rx.findall(_chapter_text)
        if not ms:
            continue
        mentions = len(ms)
        for ref, ln, bstart, bend in items:
            if not vrx.search(ln) or ln.endswith("?"):
                continue
            names = _person_names(ln, extra_stop=ent_words)
            if not names and vkey in ("create", "make", "form"):
                nm = re.search(r"\b(God|LORD)\b", ln)
                if nm:
                    names = [nm.group(1)]
            if not names:
                continue
            vpos = vrx.search(ln).start()
            npos = ln.find(names[0])
            actor_before = 1 if 0 <= npos < vpos else 0
            score = (mentions, actor_before, -bstart)
            if best is None or score > best[0]:
                best = (score, names[0], ln, _f, ref, bstart, bend, items)
    if best is None:
        return None
    _score, name, line, hdr, ref_a, bstart, bend, items = best
    mention = None
    for ref_m, text_m, ms, me in items:
        if ent_rx.search(text_m):
            if mention is None or abs(ms - bstart) < abs(mention[2] - bstart):
                mention = (ref_m, text_m, ms, me)
    if mention is not None:
        snippet_start = min(mention[2], bstart)
        snippet_end = max(mention[3], bend)
        if mention[0] != ref_a:
            display = ("#### %s\n%s\n\n#### %s\n%s"
                       % (mention[0], mention[1], ref_a, line))
        else:
            display = "#### %s\n%s" % (ref_a, line)
    else:
        snippet_start, snippet_end = bstart, bend
        display = "#### %s\n%s" % (ref_a, line)
    return ("answer", name, _make_span(ctx, whole, hdr, snippet_start,
                                       snippet_end, display))


def _who_relation_answer(q, ctx):
    """'Who was the mother/father/wife/... of <person>?' by co-occurrence."""
    m = re.match(r"^\s*who\s+(?:was|is)\s+(?:the\s+)?"
                 r"(mother|father|wife|husband|son|daughter|brother|sister)"
                 r"\s+of\s+([A-Za-z][A-Za-z' ]{2,40})\s*\??\s*$", q or "", re.I)
    if not m:
        return None
    rel, person = m.group(1).lower(), m.group(2).strip()
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None
    per_rx = re.compile(r"\b" + re.escape(person) + r"\b", re.I)
    counts = {}
    sample = {}
    for s0, s1, _hdr in ctx.get("spans") or []:
        for ln in _verse_lines(whole[s0:s1]):
            low = ln.lower()
            if rel not in low or not per_rx.search(ln):
                continue
            names = [w for w in _person_names(ln)
                     if w.lower() != person.lower()]
            for nm in set(names):
                counts[nm] = counts.get(nm, 0) + 1
                if nm not in sample or len(ln) < len(sample[nm][0]):
                    sample[nm] = (ln, _hdr, s0, s1)
    if not counts:
        return None
    name = max(counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
    ln, hdr, s0, s1 = sample[name]
    return ("answer", name, _make_span(ctx, whole, hdr, s0, s1, ln))


def _who_led_out_answer(q, ctx):
    """'Who led/brought <people> out of <place>?' by name co-occurrence."""
    m = re.match(r"^\s*who\s+(?:did\s+)?(?:lead|led|guide|guided|bring|"
                 r"brought)\s+([A-Za-z][A-Za-z' ]{2,40}?)\s+"
                 r"(?:out\s+of|out\s+from|from)\s+"
                 r"([A-Za-z][A-Za-z' ]{2,40})\s*\??\s*$", q or "", re.I)
    if not m:
        return None
    place = m.group(2).strip().lower()
    place_rx = re.compile(
        r"\b(?:out\s+(?:of|from)|from)\s+(?:the\s+land\s+of\s+)?" +
        re.escape(place) + r"\b", re.I)
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None
    counts = {}
    sample = {}
    for s0, s1, hdr in ctx.get("spans") or []:
        for ln in _verse_lines(whole[s0:s1]):
            if ln.endswith("?") or not place_rx.search(ln):
                continue
            names = _person_names(ln)
            for nm in set(names):
                counts[nm] = counts.get(nm, 0) + 1
                if nm not in sample:
                    sample[nm] = (ln, hdr, s0, s1)
    if not counts:
        return None
    name = max(counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
    ln, hdr, s0, s1 = sample[name]
    return ("answer", name, _make_span(ctx, whole, hdr, s0, s1, ln))


def _who_patient_answer(q, ctx):
    """'Who was <past-participle> by/with <thing>?' by co-occurrence."""
    m = re.match(r"^\s*who\s+(?:was|were)\s+([a-z]+)\s+"
                 r"(?:by\s+|with\s+|of\s+|in\s+)?([A-Za-z][A-Za-z' ]{2,40})"
                 r"\s*\??\s*$", q or "", re.I)
    if not m:
        return None
    raw = m.group(1).lower()
    if raw in ("the", "a", "an", "mother", "father", "first", "wisest",
               "last", "most", "born"):
        return None
    vrx, _vkey = _verb_regex(raw)
    thing = m.group(2).strip().lower()
    tw = [w for w in re.findall(r"[a-z]+", thing)
          if w not in ("the", "a", "an", "of", "by", "with")]
    if not tw:
        return None
    trx = re.compile(r"\b" + r"[^\n]{0,25}?\b".join(re.escape(w) for w in tw) +
                     r"\b", re.I)
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None
    counts = {}
    sample = {}
    for s0, s1, hdr in ctx.get("spans") or []:
        for ln in _verse_lines(whole[s0:s1]):
            if not vrx.search(ln) or not trx.search(ln):
                continue
            for nm in set(_person_names(ln)):
                counts[nm] = counts.get(nm, 0) + 1
                if nm not in sample:
                    sample[nm] = (ln, hdr, s0, s1)
    if not counts:
        return None
    name = max(counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
    ln, hdr, s0, s1 = sample[name]
    return ("answer", name, _make_span(ctx, whole, hdr, s0, s1, ln))


_SUPERLATIVE_QUALITY = {
    "wisest": "wisdom", "richest": "riches", "strongest": "strength",
    "greatest": "great", "oldest": "old", "youngest": "youth",
    "tallest": "height", "best": "good", "bravest": "courage",
    "kindest": "kindness", "holiest": "holy", "mightiest": "might",
}


def _who_first_superlative_answer(q, ctx):
    """'Who was the first/last/wisest <noun>?' by phrase co-occurrence.

    For 'first woman' there is no literal phrase in the text: the wife of
    the first man is looked up instead.
    """
    m = re.match(r"^\s*who\s+(?:was|is)\s+(?:the\s+)?([a-z]+(?:\s+[a-z]+)?)\s+"
                 r"([a-z][a-z ]{1,30}?)\s*\??\s*$", q or "", re.I)
    if not m:
        return None
    qual, noun = m.group(1).lower(), m.group(2).strip().lower()
    doc = ctx.get("doc")
    if doc is None:
        return None
    try:
        whole = doc.decode("latin-1") if hasattr(doc, "decode") else str(doc)
    except Exception:
        return None

    def _scan(quality, noun_w, phrase=False):
        counts = {}
        sample = {}
        if phrase:
            rx = re.compile(r"\b" + re.escape(quality) + r"\s+" +
                            re.escape(noun_w) + r"\b", re.I)
        else:
            nrx = re.compile(r"\b" + re.escape(noun_w) + r"\b", re.I)
            qrx = re.compile(r"\b" + re.escape(quality) + r"\b", re.I)
            rx = None
        for s0, s1, hdr in ctx.get("spans") or []:
            for ln in _verse_lines(whole[s0:s1]):
                if rx is not None:
                    if not rx.search(ln):
                        continue
                elif not nrx.search(ln) or not qrx.search(ln):
                    continue
                for nm in set(_person_names(ln)):
                    counts[nm] = counts.get(nm, 0) + 1
                    if nm not in sample or "king" in ln.lower():
                        sample[nm] = (ln, hdr, s0, s1)
        if not counts:
            return None
        name = max(counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        ln, hdr, s0, s1 = sample[name]
        return ("answer", name, _make_span(ctx, whole, hdr, s0, s1, ln))

    if qual in ("first", "1st", "last", "final", "second", "2nd"):
        word = "first" if qual in ("first", "1st") else (
            "last" if qual in ("last", "final") else "second")
        got = _scan(word, noun, phrase=True)
        if got is not None:
            return got
        if noun in ("woman", "women") and word == "first":
            got_man = _scan("first", "man", phrase=True)
            if got_man is None:
                return None
            man = got_man[1]
            pat = re.compile(
                r"\b" + re.escape(man) + r"\b[^\n]{0,60}?"
                r"called\s+(?:his|her)\s+wife[?']?s?\s+name\s+"
                r"([A-Z][a-z]{2,})", re.I)
            found = None
            for s0, s1, hdr in ctx.get("spans") or []:
                for ln in _verse_lines(whole[s0:s1]):
                    mm = pat.search(ln)
                    if mm:
                        found = mm.group(1)
                        break
                if found:
                    break
            if found:
                # prefer a line that names her with the ordinal
                # ("For Adam was first formed, then Eve") so the evidence
                # carries the question's own word
                frx = re.compile(r"\bfirst\b[^\n]{0,40}?\b" +
                                 re.escape(found) + r"\b", re.I)
                for s0, s1, hdr in ctx.get("spans") or []:
                    for ln in _verse_lines(whole[s0:s1]):
                        if frx.search(ln):
                            return ("answer", found,
                                    _make_span(ctx, whole, hdr, s0, s1, ln))
                return ("answer", found, _make_span(ctx, whole, hdr, s0, s1, ln))
            counts = {}
            sample = {}
            for s0, s1, hdr in ctx.get("spans") or []:
                for ln in _verse_lines(whole[s0:s1]):
                    low = ln.lower()
                    if man.lower() in low and "wife" in low and "name" in low:
                        for nm in set(_person_names(ln)):
                            if nm.lower() == man.lower():
                                continue
                            counts[nm] = counts.get(nm, 0) + 1
                            if nm not in sample:
                                sample[nm] = (ln, hdr, s0, s1)
            if counts:
                name = max(counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
                ln, hdr, s0, s1 = sample[name]
                return ("answer", name, _make_span(ctx, whole, hdr, s0, s1, ln))
        return None
    quality = _SUPERLATIVE_QUALITY.get(qual)
    if quality:
        return _scan(quality, noun)
    return None


def _ordered_collection_answer(q, ctx):
    """'What is the first/last <part> of <document>?' from section order.

    A document whose sections are an ordered collection (books, chapters,
    parts, steps) states its own first/last item: the answer is the top-
    level section title, cited to its file, never a retrieved prose guess.
    """
    m = _ORDINAL_COLLECTION.match(q)
    if not m:
        return None
    want = _ORDINAL_INDEX.get(m.group(1).lower())
    if want is None:
        return None
    collection = _title_key(m.group(3))
    if not collection:
        return None
    filemap = ctx.get("rust_filemap") or {}
    doc = ctx.get("doc")
    if doc is None:
        return None
    sections = ctx.get("sections") or []
    files = {}
    for s in sections:
        files.setdefault(s.get("file"), []).append(s)
    targets = []
    for f in filemap.values():
        stem = _title_key(os.path.splitext(str(f).rsplit("/", 1)[-1])[0])
        if collection == stem or collection in stem or stem in collection:
            targets.append(f)
    if not targets:
        # fall back to a title match on the document's own top heading
        for f, secs in files.items():
            top = ""
            for s in secs:
                part = (s.get("section") or "").split(" > ")[0].strip()
                if part:
                    top = part
                    break
            if top and (collection in _title_key(top)
                        or _title_key(top) in collection):
                targets.append(f)
    if not targets:
        return None
    target = targets[0]
    # The document's title is level 0; its ordered collection is level 1.
    # Sections recorded with a one-part chain have no inner collection.
    tops = []
    seen = set()
    for s in files.get(target) or []:
        chain = [p.strip() for p in (s.get("section") or "").split(" > ")
                 if p.strip()]
        if len(chain) >= 2 and chain[1] not in seen:
            seen.add(chain[1])
            tops.append((chain[1], s))
    if not tops:
        return None
    title, sec = tops[want]
    try:
        blob = doc[sec.get("start", 0):sec.get("end", 0)].decode(
            "latin-1", "replace").strip()
    except Exception:
        blob = ""
    return ("answer", title, (blob or title, target))


def definition_answer(q, ctx):
    """("answer", text, (section, file)) for a definition the archive holds.

    Returns None when the archive has no heading naming the subject, so the
    caller keeps the ordinary pipeline (and the web fallback) for questions
    the corpus genuinely cannot answer.
    """
    if not isinstance(ctx, dict) or ctx.get("doc") is None:
        return None
    # A question whose content words name a document file is a request
    # about that document, even when another page repeats the same section
    # heading.  Prefer an exact eponymous basename (schemas.md for
    # "Schemas"), then a unique owner; keep this ahead of the heading scan.
    try:
        _oc = _ordered_collection_answer(q, ctx)
        if _oc is not None:
            return _oc
        _ta = _doc_title_answer(q, ctx)
        if _ta is not None:
            return _ta
        toks = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9]{1,}", q)
                if w.lower() not in STOPQ and w.lower() not in STRIP]
        wstems = {stem5(w) for w in toks
                  if not any(c.isdigit() for c in w)}
        filemap = ctx.get("rust_filemap") or {}
        owners = [fn for fn in filemap.values()
                  if wstems and all(st in str(fn).lower() for st in wstems)]
        topic_slug = "-".join(re.findall(r"[a-z0-9]+", q.lower()
                                         .replace("what is", " ")))
        exact = [fn for fn in owners
                 if str(fn).rsplit("/", 1)[-1].lower().rsplit(".", 1)[0]
                 == topic_slug]
        owner = exact[0] if len(exact) == 1 else (
            owners[0] if len(owners) == 1 else None)
        if owner is not None:
            for s0, s1, hdr in ctx.get("spans") or []:
                if hdr == owner:
                    tx = ctx["doc"][s0:s1].decode("latin-1", "replace").strip()
                    if tx:
                        return ("answer", tx[:1600], (owner, owner))
    except Exception:
        pass
    if definition_subject(q) is None:
        return None
    pick = _defn_scan(ctx, q)
    if pick is None:
        return None
    _score, name, pos, lvl, end, fname = pick
    body = _defn_body(ctx, pos, lvl, end)
    # the manual stores curly quotes as a bare "?" token; a question mark
    # attached to a word is real punctuation and is left alone
    body = re.sub(r"(?<=\s)\?(?=\s)", '"', body)
    body = re.sub(r"(?<=\s)\?([,.;:])", r'"\1', body)
    sents = []
    for s in re.split(r"(?<=[.!?])\s+", body):
        s = " ".join(s.split())
        if len(s) < 30 or re.search(r"\s\?[,\s]", s) \
                or _DEFN_SKIP.search(s):
            continue
        if s not in sents:
            sents.append(s)
    if not sents:
        return None
    definition = sents[0]
    specifics = " ".join(sents[1:3])
    out = definition
    if specifics:
        out += "\n\nFrom the manual: %s" % specifics
    out += "\n\nFrom %s > %s." % (fname, name)
    return ("answer", out, (name, fname))
