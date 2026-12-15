# ruff: noqa: F405  # star re-exports consumer_text names
"""Architecture and diagram answers for the consumer QA model.

Split out of consumer_extract.py; re-exported there so existing
`consumer_extract.diagram_answer` paths keep working.
"""
import re

try:
    from .consumer_text import *  # noqa: F401,F403,F405
except ImportError:  # loaded flat (script/test path inserts)
    from consumer_text import *  # noqa: F401,F403,F405


_DIAG_STRIP = {"diagram", "chart", "flowchart", "graph", "timeline",
               "visualize", "visualise", "draw", "me", "make", "create",
               "show", "a", "an", "of", "the", "for", "please", "us"}


def _mmd_label(s, n=80):
    """A mermaid-safe label: no quotes, braces or backticks, trimmed at a
    word boundary."""
    s = re.sub(r"[\"'`{}<>|]", "", md_clean(s))
    s = " ".join(s.split())
    if len(s) > n:
        cut = s[:n].rfind(" ")
        s = (s[:cut] if cut > 30 else s[:n]).rstrip(" ,;") + "..."
    return s


def _diagram_steps(tx):
    """Ordered numbered lines in a span become a flowchart, in document
    order."""
    steps = [_mmd_label(m.group(2)) for m in
             re.finditer(r"^\s*(\d{1,2})[\.\):-]\s+(\S.*)$", tx, re.M)]
    ordered, seen = [], set()
    for label in steps:
        if label and label.lower() not in seen:
            seen.add(label.lower())
            ordered.append(label)
    if len(ordered) < 3:
        return None
    lines = ["flowchart TD"]
    for i, label in enumerate(ordered[:14]):
        lines.append('    n%d["%s"]' % (i + 1, label))
    for i in range(1, min(len(ordered), 14)):
        lines.append("    n%d --> n%d" % (i, i + 1))
    return "```mermaid\n%s\n```" % "\n".join(lines)


def _diagram_map(tx):
    """Explicit mapping pairs become directed edges: a two-column table
    (rows after its separator line) or 'A -> B' lines. A definition table
    (its second column is prose - 'H029 | package name resembles a far more
    popular one') is NOT a mapping: the edge count guard would draw a
    nonsense graph of rules pointing at their own descriptions."""
    edges, seen = [], set()
    data = []
    for r in re.findall(r"^\s*\|(.+)\|\s*$", tx, re.M):
        if re.match(r"^[\s:|-]+$", "|" + r):
            data = []          # the separator: the header row above is dropped
            continue
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0] and cells[1]:
            data.append((cells[0], cells[1]))
    if len(data) >= 2:
        pairs = [(a, b) for a, b in data if len(b.split()) <= 3]
    else:
        pairs = [(m.group(1), m.group(2).strip()) for m in
                 re.finditer(r"^\s*([A-Za-z0-9_.-]{1,24})\s*(?:->|=>)\s*(\S.*)$",
                             tx, re.M)]
    for a, b in pairs:
        k = (a.lower(), b.lower())
        if k in seen:
            continue
        seen.add(k)
        edges.append((a, b))
    if len(edges) < 2:
        return None
    names = []
    for a, b in edges[:24]:
        for nm in (a, b):
            if nm not in names:
                names.append(nm)
    lines = ["graph LR"]
    for i, nm in enumerate(names[:40]):
        lines.append('    m%d["%s"]' % (i + 1, _mmd_label(nm, 40)))
    for a, b in edges[:24]:
        lines.append("    m%d --> m%d" % (names.index(a) + 1, names.index(b) + 1))
    return "```mermaid\n%s\n```" % "\n".join(lines)


ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def _trim_tail(snip):
    while snip and re.search(
            r"\b(?:is|are|was|were|on|at|the|a|an|of|for|to|now)\b[\s.:,;]*$",
            snip):
        snip = re.sub(
            r"\b(?:is|are|was|were|on|at|the|a|an|of|for|to|now)\b[\s.:,;]*$",
            "", snip).strip()
    return snip


def _timeline_events(tx):
    """Dated lines in a span become (date, snippet) events; the date is cut
    from the snippet and dangling prepositions trimmed. Changelog dates live
    in ISO format inside bare date headings ("## 2026-12-05"), where the
    event text is the NEXT line - a pending date attaches to it."""
    evs, pend = [], []
    for ln in tx.split("\n"):
        st = re.sub(r"^#+\s*", "", " ".join(ln.split()))
        if not st or st.startswith(("|", ">", "```")):
            continue
        dms = list(DATE.finditer(st)) + list(ISO_DATE.finditer(st))
        if dms:
            snip = _mmd_label(
                re.sub(DATE, "", re.sub(ISO_DATE, "", st)), 60)
            snip = _trim_tail(snip.lstrip(":- ").strip())
            if snip:
                evs.append((dms[0].group(1), snip))
            else:
                pend.append(dms[0].group(1))
        elif pend:
            snip = _mmd_label(st, 60)
            if snip:
                for dt in pend:
                    evs.append((dt, snip))
                pend = []
    return evs


# ---------- the architecture graph: relations scattered across all files ----------
# Measured on five real repos (trustsight, harness, dsh-totem, laya,
# xmlstreamer-ng): the component vocabulary of prose docs is backticked code
# identifiers, and a relation is one verb with its nearest mention before
# (subject) and after (object) inside tight, clause-free gaps. Every edge is
# a real sentence; the graph cites how many files it was composed from.

_ARCH_VERBS = ("watches|monitors|observes|sees|feeds|fed to|calls|invokes|uses|"
               "triggers|primes|correlates|owns|manages|drives|produces|emits|"
               "sends|reads|writes|tracks|indexes|scores|filters|routes|"
               "stores|serves|exposes|queries|remembers|recogni[sz]es|detects|"
               "scans|collects|aggregates|normalizes|parses|decodes|validates|"
               "reports|logs|pins|replaces|wraps|wired to|built on|builds on|"
               "depends on|maps to|talks to|reports to|delegates to|extends|"
               "launches|streams|cuts|carries|handles|mediates|bridges|"
               "implements|reads|read|treats|treat|ignores|ignore|strips|"
               "strip|scopes to|scope to|splits|split|masks|mask|unwraps|"
               "unwrap|requires|require|keeps|keep|collapses|collapse|"
               "resolves|resolve|aligns|align|demotes|demote|credits|credit|"
               "dedupes|dedupe|joins|join|narrows|narrow|caches|cache")
_ARCH_VERB_RE = re.compile(r"\b(" + _ARCH_VERBS + r")\b", re.I)
_ARCH_CODEISH = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,39}$")
_ARCH_MD = re.compile(r"^(?:#{1,6}\s|[-*>|]\s|\d+[.)]\s|```|\||!\[)")
_ARCH_PRONOUN = re.compile(r"\b(?:it|they|he|she|we|you|this|that|these|"
                           r"those)\s*$", re.I)
_ARCH_BREAKER = re.compile(r"[.!?;:]")
_ARCH_NOT_COMP = {"none", "true", "false", "int", "str", "bool", "self", "cls",
                  "list", "dict", "float", "null", "yes", "no", "the", "a",
                  "an", "it", "this", "that", "these", "those", "them",
                  "they", "we", "us", "him", "her", "me", "there", "here",
                  "one", "two", "three", "four", "five", "six", "seven",
                  "eight", "nine", "ten", "if", "when", "why", "how", "what",
                  "where"}
_ARCH_CLAUSE = ("that|which|who|whom|when|because|while|so|if|but|and|or|"
                "how|what|why|whether|before|after|during|across|against|"
                "between|with|without|from|into|onto|to|for|as|by|on|at|in|"
                "over|under|than|then|once|where|is|are|was|were|does|do|"
                "inside|outside|within|near|it|they|them|their|his|her|our|"
                # a mid-phrase article means the noun phrase has ENDED -
                # "carries a directive the watchdog executes" must not
                # become one node "directive the watchdog executes"; the
                # optional article a leading NP may carry is consumed by
                # the (?:the|a|an|its) prefix in _ARCH_NP, never by _ARCH_W
                "the|a|an")
_ARCH_W = r"(?!%s)[a-z][a-z0-9_-]*" % _ARCH_CLAUSE
# an NP object that starts with a modal or aux verb is a verb phrase the
# sentence continues with ("review cache would need ..."), never a thing
_ARCH_MODAL = re.compile(r"^(?:would|will|shall|should|could|might|must|can|"
                        r"may|need|needs|want|wants|have|has|had|be|been|"
                        r"get|gets|got)\b", re.I)
_ARCH_NP = r"(?:(?:the|a|an|its)\s+)?(?:%s(?:\s+(?:of\s+)?%s){0,3})" % (
    _ARCH_W, _ARCH_W)
_ARCH_PROSE_REL = re.compile(
    r"(?:^|[.!?]\s+|\n)"
    r"(?P<a>(?:[A-Z][a-z0-9]+(?:[ _-][A-Za-z0-9]+)*|[A-Z]{2,}[0-9]*|"
    r"[A-Z]0*\d{1,4}|[A-Z](?=[\s,.:]))"
    r"(?:\s*(?:/|,|, and|and)\s*[A-Z]0*\d{1,4})*)\s+"
    r"(?P<v>" + _ARCH_VERBS + r")\s+"
    r"(?P<b>" + _ARCH_NP + r")")
# a noun-phrase object matched at a known position (backtick-pass fallback)
_ARCH_NP_AFTER = re.compile(r"\s*(?:(?:the|a|an|its)\s+)?((" + _ARCH_W
                            + r")(?:\s+(?:of\s+)?" + _ARCH_W + r"){0,3})")
_ARCH_PROSE_COMP = re.compile(
    r"(?:[A-Z]0*\d{1,4}|[A-Z]{2,}[0-9]*|[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+|"
    r"[A-Z]-series|[A-Z][a-z0-9]+|[A-Z])")
# measured on the trustsight archive: a rule id (h017, g003 - one of dozens
# of sibling findings, self-described by its own file) and a POSIX utility
# the prose cites (printf, tee - external tools) both accumulate enough
# relations to pass the block bar, but neither is architecture: a rule is
# DATA the system owns (it gets the roster question - "what is the G
# series"), a utility is an edge. Cross-file corroboration does NOT
# separate them (h017: 3 files; printf: 7 files; measured), entity class
# does.
_ARCH_RULE_ID = re.compile(r"^[a-z]\d{2,4}$")
_ARCH_UTILITY = {
    "printf", "echo", "tee", "cat", "curl", "wget", "sha256sum", "setsid",
    "nohup", "make", "meson", "cmake", "pip", "git", "tar", "gzip", "sort",
    "grep", "awk", "sed", "touch", "chmod", "mkdir", "cp", "mv", "rm", "ln",
    "env", "sh", "bash", "python", "python3", "node", "npm", "jq", "xargs",
    "ls", "sudo", "systemctl"}


def _arch_sentences(txt):
    """Markdown-aware unwrap (blockquotes are prose, wrapped lines join),
    then split on sentence enders - lowercase continuations included,
    because over-splitting is harmless for gap-limited extraction. List
    items are stripped of their markers and bold wrappers: changelogs and
    spec sheets state their facts as bullets, and dropping the marker keeps
    those sentences extractable."""
    paras, buf = [], ""
    for ln in txt.split("\n"):
        st = re.sub(r"^>\s?", "", ln.strip())
        st = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", st)
        st = st.replace("**", "")
        if not st or _ARCH_MD.match(st):
            if buf:
                paras.append(buf)
            buf = ""
            continue
        buf = (buf + " " + st).strip() if buf else st
    if buf:
        paras.append(buf)
    out = []
    for p in paras:
        for s in re.split(r"(?<=[.!?;])\s+", p):
            s = s.strip()
            if s:
                out.append(s)
    return out


def _arch_gap(g):
    """The gap between two mentions with other code spans removed: our own
    closing tick opens the gap, the object's opening tick closes it, and a
    file path inside must not read as a sentence breaker."""
    if g.startswith("`"):
        g = g[1:]
    if g.endswith("`"):
        g = g[:-1]
    return re.sub(r"`[^`]*`", " ", g)


def _arch_mentions(s):
    out = []
    for m in re.finditer(r"`([^`\n]{1,40})`", s):
        name = m.group(1).strip()
        if "/" in name or len(name) < 2 \
                or not _ARCH_CODEISH.fullmatch(name) \
                or name.lower() in _ARCH_NOT_COMP:
            continue          # a path or a loop variable is not a component
        out.append((m.start(1), m.end(1), name))
    return out


def _arch_backtick_edges(s):
    """backtick -> backtick: one edge per verb, nearest mentions around it."""
    out = []
    ms = _arch_mentions(s)
    if not ms:
        return out
    for v in _ARCH_VERB_RE.finditer(s):
        subjs = []
        for i in range(len(ms) - 1, -1, -1):
            p0, p1, name = ms[i]
            if p1 > v.start():
                continue
            gap = _arch_gap(s[p1:v.start()])
            if len(gap) <= 50 and not _ARCH_BREAKER.search(gap) \
                    and not _ARCH_PRONOUN.search(gap):
                # a compound subject ("`H017`/`C016` scope to hook bodies")
                # states the relation for every part joined by a bare
                # separator, so walk back through "/"- and "and"-joins
                subjs = [name]
                j = i - 1
                while j >= 0:
                    q0, q1, qname = ms[j]
                    g2 = _arch_gap(s[q1:p0]).strip()
                    if g2 in ("/", ",", "and", "and,") or g2.strip("/") == "":
                        subjs.append(qname)
                        p0, p1 = q0, q1
                        j -= 1
                    else:
                        break
            break
        if not subjs:
            continue
        obj, obj_kind = None, None
        for p0, p1, name in ms:
            if p0 >= v.end():
                gap = _arch_gap(s[v.end():p0])
                if len(gap) <= 40 and not _ARCH_BREAKER.search(gap) \
                        and not re.search(r"\b(?:that|which|who)\b", gap):
                    obj, obj_kind = name, "code"
                break
        if obj is None:
            # no backticked object within reach: a clean short noun phrase
            # right after the verb is still an honest object ("`H017`
            # strips a literal re-exec opener"); an immediately following
            # backtick span extends it ("treats an escaped `$(...)`")
            nm = _ARCH_NP_AFTER.match(s, v.end())
            if nm:
                b = re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "",
                           nm.group(1).strip(), flags=re.I)
                mm = re.match(r"\s*`([^`]{2,30})`", s[nm.end():])
                if mm and b:
                    b = (b + " " + mm.group(1)).strip()
                    b = re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "",
                               b, flags=re.I)
                if b and 1 <= len(b.split()) <= 4 and len(b) >= 3 \
                        and b.lower() not in _ARCH_NOT_COMP \
                        and not _ARCH_MODAL.match(b):
                    obj, obj_kind = b, "np"
        if obj is None:
            continue
        for subj in subjs:
            if obj.lower() == subj.lower():
                continue
            out.append((subj, v.group(1).lower(), obj, "code", obj_kind))
    return out


def _arch_prose_edges(s):
    """Component-shaped subject + short noun-phrase object, for corpora that
    never use backticks (measured on the trustsight rule docs). A compound
    subject ("H108/H017 ignore...") states the relation for EVERY part."""
    out = []
    for m in _ARCH_PROSE_REL.finditer(s):
        a = re.sub(r"^(?:the|a|an|its)\s+", "", m.group("a").strip(), flags=re.I)
        b = re.sub(r"\s+", " ", re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "",
                                      m.group("b").strip(), flags=re.I))
        mm = re.match(r"\s*`([^`]{2,30})`", s[m.end():])
        if mm and b:
            b = (b + " " + mm.group(1)).strip()
        if b:
            b = re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "", b, flags=re.I)
        if not b or len(b) < 3 or len(b.split()) > 5 or b.lower() in _ARCH_NOT_COMP \
                or _ARCH_MODAL.match(b):
            continue
        for part in re.split(r"\s*(?:/|,|, and|and)\s*", a):
            part = part.strip()
            if not part or part.lower() in _ARCH_NOT_COMP:
                continue
            if not _ARCH_PROSE_COMP.fullmatch(part):
                continue
            if b.lower() == part.lower():
                continue
            out.append((part, m.group("v").lower(), b, "prose", "np"))
    return out


def _arch_span_edges(tx):
    """All component relations one span states."""
    edges = []
    tx = re.sub(r"```.*?```", "", tx, flags=re.S)
    for s in _arch_sentences(tx):
        if len(s) > 700:
            continue
        edges.extend(_arch_backtick_edges(s))
        edges.extend(_arch_prose_edges(s))
    return edges


_ARCH_CHANGELOG = {"replaces", "renames", "renames to", "renamed", "adds",
                   "removes", "removed", "drops", "dropped", "deprecates"}


def _arch_edge_weight(e):
    """3 = both endpoints backticked code ids, 2 = one code endpoint,
    1 = prose only; +1 when two or more files state the same relation.
    Changelog verbs (schema renames, removals) floor at 1: they are real
    facts but they are history, not architecture."""
    if e["v"] in _ARCH_CHANGELOG:
        return 1
    t = 3 if e["sa"] == "code" and e["sb"] == "code" else \
        (2 if "code" in (e["sa"], e["sb"]) else 1)
    if len(e["hdrs"]) >= 2:
        t += 1
    return t


def _arch_answer(q, ctx):
    """One graph composed from the component relations the archive states
    across ALL its files - per component first, then the big picture as a
    composition of blocks: only code-named components with enough evidenced
    relations become blocks, prose nouns stay leaves inside them, and a
    sparse archive falls back to the flat picture. Every edge is a real,
    cited sentence; naming a component narrows to its one-hop
    neighbourhood; nothing is ever invented."""
    d = ctx["doc"].decode("latin-1")
    raw, seen = [], {}
    for s0, s1, hdr in ctx["spans"]:
        for a, v, b, sa, sb in _arch_span_edges(d[s0:s1]):
            k = (a.lower(), v, b.lower())
            e = seen.get(k)
            if e is None:
                e = {"a": a, "v": v, "b": b, "sa": sa, "sb": sb,
                     "hdrs": set()}
                seen[k] = e
                raw.append(e)
            e["hdrs"].add(hdr)
    m = re.search(r"\barchitect\w*\s+(?:of|for)\s+(?:the\s+)?"
                  r"([A-Za-z_][\w.:-]*)", q, re.I)
    if m:
        tgt = m.group(1).lower()
        sel = [e for e in raw if tgt in (e["a"].lower(), e["b"].lower())]
        if not sel:
            return ("abstain", "no relations mention %s in the archive" % tgt,
                    None)
        return _arch_flat(sel)
    if not raw:
        return ("abstain", "no component relations found in the archive - "
                "the documents never state one named component doing "
                "something to another", None)
    comp = {}
    for e in raw:
        w = _arch_edge_weight(e)
        for name, kind in ((e["a"].lower(), e["sa"]),
                           (e["b"].lower(), e["sb"])):
            st = comp.setdefault(name, {"w": 0, "aw": 0, "code": False,
                                        "files": set(),
                                        "name": e["a"]
                                        if name == e["a"].lower() else e["b"]})
            st["w"] += w
            if e["v"] not in _ARCH_CHANGELOG:
                st["aw"] += w
            st["files"] |= e["hdrs"]
            if kind == "code":
                st["code"] = True
    blocks = {n for n, st in comp.items()
              if st["code"] and st["aw"] >= 3
              and not _ARCH_RULE_ID.fullmatch(n)
              and n not in _ARCH_UTILITY}
    if len(blocks) < 3 or len(raw) < 6:
        # a sparse archive reads better as one flat picture
        return _arch_flat(raw[:40])
    return _arch_composed(raw, comp, blocks)


def _arch_flat(sel):
    """The flat picture: every stated relation in span order, capped."""
    sel = sel[:40]
    names, srcs = [], set()
    for e in sel:
        srcs |= e["hdrs"]
        for nm in (e["a"], e["b"]):
            if nm.lower() not in [x.lower() for x in names]:
                names.append(nm)
    idx = {nm.lower(): i + 1 for i, nm in enumerate(names[:60])}
    lines = ["graph LR"]
    for i, nm in enumerate(names[:60]):
        label = re.sub(r"[\"`{}<>|]", "", nm)[:40]
        lines.append('    m%d["%s"]' % (i + 1, label))
    for e in sel:
        if e["a"].lower() in idx and e["b"].lower() in idx:
            lines.append('    m%d -- "%s" --> m%d'
                         % (idx[e["a"].lower()], e["v"], idx[e["b"].lower()]))
    return ("answer", "```mermaid\n%s\n```\n\n*%d relations from %d files*"
            % ("\n".join(lines), len(sel), len(srcs)), None)


def _arch_composed(raw, comp, blocks):
    """The big picture as a composition of component blocks: each block is
    one code-named component with its best-evidenced relations drawn inside
    it, blocks link to blocks when the archive states the relation (one
    arrow per pair, the best-evidenced verb as its label), prose nouns stay
    leaves inside their block, and unqualified noise never enters."""
    order = sorted(blocks, key=lambda n: (-comp[n]["aw"], n))[:12]
    bset = set(order)
    lines, nid, drawn = ["graph LR"], {}, []

    def node(name):
        k = name.lower()
        if k not in nid:
            nid[k] = "m%d" % (len(nid) + 1)
            label = re.sub(r"[\"`{}<>|]", "", name)[:40]
            lines.append('    %s["%s"]' % (nid[k], label))
        return nid[k]

    sg = {n: "SG%d" % (i + 1) for i, n in enumerate(order)}
    for n in order:
        label = re.sub(r"[\"`{}<>|]", "", comp[n]["name"])[:40]
        lines.append('    subgraph %s["%s"]' % (sg[n], label))
        rep = node(n)
        inc = [e for e in raw if n in (e["a"].lower(), e["b"].lower())
               and not (e["a"].lower() in bset and e["b"].lower() in bset)]
        for e in sorted(inc, key=_arch_edge_weight, reverse=True)[:4]:
            if e["a"].lower() == n:
                leaf = node(e["b"])
                lines.append('    %s -- "%s" --> %s' % (rep, e["v"], leaf))
            else:
                leaf = node(e["a"])
                lines.append('    %s -- "%s" --> %s' % (leaf, e["v"], rep))
            drawn.append(e)
        lines.append("    end")
    pair = {}
    for e in sorted(raw, key=_arch_edge_weight, reverse=True):
        ea, eb = e["a"].lower(), e["b"].lower()
        if ea in bset and eb in bset and ea != eb and (ea, eb) not in pair:
            pair[(ea, eb)] = e
            lines.append('    %s -- "%s" --> %s'
                         % (sg[ea], e["v"], sg[eb]))
            drawn.append(e)
    files = set()
    for e in drawn:
        files |= e["hdrs"]
    return ("answer", "```mermaid\n%s\n```\n\n*%d relations across %d files, "
            "composed from %d component blocks (%d relations stated in all)*"
            % ("\n".join(lines), len(drawn), len(files), len(order), len(raw)),
            None)


def diagram_answer(q, L, ctx):
    """Build a mermaid diagram only from structure the archive shows: ordered
    steps become a flowchart, explicit mapping pairs edges, dated events a
    timeline, and an architecture question composes one graph from the
    component relations scattered across ALL files. No structure -> refusal,
    never an invented picture."""
    if re.search(r"\barchitect", q, re.I) or re.search(r"\bblueprints?\b", q, re.I):
        return _arch_answer(q, ctx)
    topic = " ".join(w for w in re.findall(r"[a-z]+", q.lower())
                     if w not in FILLER and w not in _DIAG_STRIP)
    spans = ranked_spans(topic, L, ctx) if topic else []
    # the diagram must be ABOUT what was asked: a retrieved span only counts
    # when the topic's stems actually occur in it (the same attestation the
    # date branch uses - without it "diagram the teapot" happily drew the
    # delivery dates of whatever BM25 returned first). The TOPIC attests, not
    # the question: anchor_stems treats "delivery" as structure ("preferred
    # delivery date" - the object anchors), so "diagram the delivery
    # timeline" would otherwise attest against nothing and refuse.
    stems = {stem5(w) for w in topic.split()}
    if stems:
        spans = [(tx, hdr) for tx, hdr in spans
                 if anchor_positions(tx, stems)]
    if "timeline" in q.lower():
        # the user NAMED the picture: dated events or an honest refusal - a
        # steps list found elsewhere would be a different diagram than the
        # one asked for
        if spans:
            evs, srcs, seen = [], [], set()
            for tx, hdr in spans[:6]:
                got = _timeline_events(tx)
                if got:
                    srcs.append(hdr)
                for dt, snip in got:
                    k = (dt, snip[:30].lower())
                    if k not in seen:
                        seen.add(k)
                        evs.append((dt, snip))
            if len(evs) >= 2:
                lines = ["timeline"]
                if topic:
                    lines.append("    title %s" % _mmd_label(topic, 60))
                for dt, snip in evs[:15]:
                    lines.append("    %s : %s" % (dt, snip))
                return ("answer", "```mermaid\n%s\n```" % "\n".join(lines),
                        (spans[0][0], ", ".join(srcs[:4]) or spans[0][1]))
            return ("abstain", "no dated events found"
                    + (" for %s" % topic if topic else ""), None)
        return ("abstain", "no document retrieved for the timeline", None)
    for tx, hdr in spans[:6]:
        mmd = _diagram_steps(tx) or _diagram_map(tx)
        if mmd:
            return ("answer", mmd, (tx, hdr))
    if spans:
        evs, srcs, seen = [], [], set()
        for tx, hdr in spans[:6]:
            got = _timeline_events(tx)
            if got:
                srcs.append(hdr)
            for dt, snip in got:
                k = (dt, snip[:30].lower())
                if k not in seen:
                    seen.add(k)
                    evs.append((dt, snip))
        if len(evs) >= 2:
            lines = ["timeline"]
            if topic:
                lines.append("    title %s" % _mmd_label(topic, 60))
            for dt, snip in evs[:15]:
                lines.append("    %s : %s" % (dt, snip))
            return ("answer", "```mermaid\n%s\n```" % "\n".join(lines),
                    (spans[0][0], ", ".join(srcs[:4]) or spans[0][1]))
    return ("abstain",
            "no diagrammable structure (steps, mappings or dated events) found"
            + (" for %s" % topic if topic else ""), None)


