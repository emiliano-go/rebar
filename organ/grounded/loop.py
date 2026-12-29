"""The looped document graph: one state per question, moves over it, checks that reopen it.

State: the question, what is known (each fact is a quoted sentence or a computed value, with its
source document and the move that produced it), what is still missing (open items, each with the
reason it is open), and the moves made so far (each with a reason and an outcome).

Moves (MOVE_KINDS), each a small organ:
- search     : the question as asked, through the chooser (ranker, reader, verifier) and quote.accept
- alt_search : the question without its function words, or its names alone (a reopened search)
- follow     : a name found in a known fact becomes the query of a second search
- table      : the row named by an anchor, the column named by a header word, quoted verbatim
- compare    : one search per named entity, the two numbers compared in code
- compute    : one search per named entity, the numbers summed in code (the expression is shown)
- parts      : "X and Y" questions: each part is searched; both must be quoted
- ask        : the state is ambiguous (two different quoted answers); the user is asked
- decline    : the budget is spent or nothing is left to try; the reason is given

Every move passes a check (anchors in the quoted paragraph with word boundaries, quote accepted,
answer present). A failed check adds an open item with its reason and the loop chooses again; it
does not end. MAX_MOVES and MAX_SEARCHES bound the run.

The picker (organ/grounded/loop_picker.py) scores the legal moves. Without trained weights the
picker is the rule order below, and the trace says so: "picker": "rules". Trained weights live in
models_rust_new/loop_picker/picker.json and are fitted by training/loop/train_picker.py from the
journal of checked outcomes (never from gold answers).
"""
from __future__ import annotations

from core_py import observe
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from organ.consumer.memory_concise import tokens as content_tokens
from organ.grounded.quote import spans as quote_spans

MAX_MOVES = 8
MAX_SEARCHES = 6
MOVE_KINDS = ("search", "alt_search", "follow", "table", "compare", "compute", "parts", "ask", "decline")
LAST_RESORT = ("ask", "decline")

_WH = {"who", "what", "which", "when", "where", "how"}
_COMMON = {"Who", "What", "Which", "How", "When", "Where", "The", "A", "An", "Is", "Does", "Do",
           "On", "In", "Of", "And", "Or", "Are", "Was", "Were", "It", "This", "That", "Team",
           "Between", "For", "From", "With", "At", "By", "If", "Can", "Could", "Would", "Tell", "Find",
           "Give", "Show", "Please", "Compare", "Whose", "Whom", "Why", "Has", "Have", "Did", "Do"}
_FUNCTION = {"the", "a", "an", "is", "are", "was", "of", "to", "for", "by", "in", "on", "and", "or",
             "what", "which", "who", "how", "much", "does", "do", "did", "that", "this", "with", "its",
             "it", "me", "my", "your", "tell", "can", "you", "please", "from", "at", "be", "as"}
_NESTED = re.compile(r"\bthe [\w-]+ (?:that|which|who) \w+", re.I)      # "the team that maintains X"
_COMPARE = re.compile(r"\b(cheaper|less expensive|more expensive|dearer|more costly|bigger|smaller|"
                      r"more|less|larger|higher|lower)\b", re.I)
_TOTAL = re.compile(r"\b(total|sum|altogether|combined|in total|add up)\b", re.I)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CAPRUN = re.compile(r"(?:[A-ZÀ-Ý][\wÀ-ÿ-]*)(?:\s+[A-ZÀ-Ý][\wÀ-ÿ-]*)*")
_CODE = re.compile(r"\b[A-Za-z]*\d[\w-]*\b")


def _has(window: str, word: str) -> bool:
    """A name as a whole word: 'Bav' is not in 'Bavo'."""
    return re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", window) is not None


def anchors(question: str) -> list[str]:
    """Names and codes of a question: capitalised words that are not its opener, and codes."""
    out, run = [], []
    end = None
    for m in re.finditer(r"[A-ZÀ-Ý][\wÀ-ÿ-]*|\b[A-Za-z]*\d[\w-]*", question):
        if m.group() in _COMMON:
            continue
        if run and question[end:m.start()] != " ":
            out.append(" ".join(run))
            run = []
        run.append(m.group())
        end = m.end()
    if run:
        out.append(" ".join(run))
    return list(dict.fromkeys(out))


def _names(question: str, docs: list[tuple[str, str]]) -> list[str]:
    """anchors(), without an opening word the documents never write as a name. A sentence's first
    word is capital whatever it is ("List", "Quién", "According"), in any language."""
    names = anchors(question)
    opener = re.match(r"\W*([\wÀ-ÿ-]+)", question)
    if names and opener and names[0].split()[0] == opener.group(1):
        inside = re.compile(r"[\w,;:] " + re.escape(opener.group(1)) + r"(?![\w-])")
        if not any(inside.search(text) for text, _ in docs):
            rest = names[0].split()[1:]
            names = ([" ".join(rest)] if rest else []) + names[1:]
    return names


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[\w-]+", text)}


def _paragraph(doc: str, start: int) -> str:
    left = doc.rfind("\n\n", 0, start)
    right = doc.find("\n\n", start)
    return doc[left + 2 if left >= 0 else 0: right if right >= 0 else len(doc)]


@dataclass
class Fact:
    text: str            # the quoted sentence, verbatim (or the computed expression)
    doc: str             # the document it came from (its file name)
    move: int            # the move that produced it
    value: str = ""      # the number or name the step relies on, if any


@dataclass
class Move:
    id: int
    kind: str
    arg: str
    reason: str
    outcome: str = "pending"   # "ok" or "fail: <why>"
    picker: str = "rules"


@dataclass
class State:
    question: str
    names: list[str] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    moves: list[Move] = field(default_factory=list)
    searches: int = 0
    queries: set = field(default_factory=set)
    followed: set = field(default_factory=set)
    tables_seen: bool = False
    answer: str | None = None
    headline: str | None = None     # the computed or compared answer, stated before the quotes
    ambiguous: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"question": self.question, "names": self.names,
                "known": [{"text": f.text, "doc": f.doc, "move": f.move, "value": f.value} for f in self.facts],
                "missing": self.missing, "searches": self.searches, "moves": len(self.moves),
                "answered": self.answer is not None, "nested": bool(_NESTED.search(self.question))}


# ---------- legal moves -------------------------------------------------------------------------

def legal(st: State) -> list[Move]:
    """Candidate moves, each with the reason it is legal now. Repeats (same kind and argument)
    are never offered again."""
    out: list[Move] = []
    tried = {(m.kind, m.arg) for m in st.moves}

    def offer(kind, arg, reason):
        if (kind, arg) not in tried and len(st.moves) < MAX_MOVES:
            out.append(Move(len(st.moves), kind, arg, reason))

    q = st.question
    offer("search", q, "the question as asked")
    names_only = " ".join(st.names)
    if names_only:
        offer("alt_search", names_only, "reopened: the names of the question alone")
    content = " ".join(w for w in re.findall(r"[\w-]+", q) if w.lower() not in _FUNCTION)
    if content and content != q:
        offer("alt_search", content, "reopened: the question without function words")
    if st.facts and _NESTED.search(q) and not st.answer:
        for f in st.facts:
            for cand in _candidates(f.text, st):
                if cand not in st.followed:
                    offer("follow", cand, f"name {cand!r} found in fact of move {f.move}; search it")
    if len(st.names) == 2 and _COMPARE.search(q):
        offer("compare", "|".join(st.names), "question compares named entities")
    if len(st.names) >= 2 and _TOTAL.search(q):
        offer("compute", "|".join(st.names), "question asks a total of named entities")
    if st.tables_seen and st.names:
        offer("table", st.names[0], "a table was returned by the search; its row is named")
    if " and " in q.lower():
        offer("parts", q, "the question has two parts")
    if st.ambiguous:
        offer("ask", q, "two sentences answer it differently; ask the user")
    offer("decline", q, "no move is left that can answer it")
    return out


def _candidates(sentence: str, st: State) -> list[str]:
    """Names in a fact that could be searched next: capitalised runs and codes that are not the
    question's words, not the question's names and not function words."""
    seen_words = _tokens(st.question) | {n.lower() for n in st.names}
    out = []
    for m in list(_CAPRUN.finditer(sentence)) + list(_CODE.finditer(sentence)):
        for w in m.group().split():
            if w in _COMMON or w in st.names or w.lower() in seen_words or w.lower() in _FUNCTION:
                continue
            if w not in out:
                out.append(w)
    return out


# ---------- moves -------------------------------------------------------------------------------

def _quote(query: str, docs: list[tuple[str, str]], models, need: list[str],
           info_out: dict | None = None) -> list[tuple[str, str, str]]:
    """Accepted sentences the chooser picks for `query`, whose paragraph holds every name in `need`.
    Returns (sentence, doc file name, paragraph) triples. Names are matched as whole words."""
    from organ.grounded.choose import selection
    texts, files = [], []
    for text, name in docs:
        body = text.split("\n", 1)[1] if text.startswith("###") and "\n" in text else text
        if body.strip():
            texts.append(body)
            files.append(name)
    if not texts:
        return []
    reader, ranker, verifier = models
    pool = quote_spans(texts)
    if not pool:
        return []
    selected, info = selection(query, texts, pool, reader, ranker, verifier)
    if info_out is not None:
        info_out.update({k: v for k, v in info.items()
                         if k not in ("sentences", "rows")})
    out = []
    for i in selected:
        sentence = info["sentences"][i]
        doc_index = pool[i].src
        window = _paragraph(texts[doc_index], texts[doc_index].find(sentence))
        if all(_has(window, a) for a in need):
            out.append((sentence, files[doc_index], window))
    return out


def _claim(sentence: str, names: list[str]) -> tuple[frozenset, frozenset]:
    """(what is said, the value said): the plain words of a sentence, stemmed, against its other
    names and numbers. Two sentences with the same first part and no shared value disagree."""
    values = {w for w in re.findall(r"[A-ZÀ-Ý][\wÀ-ÿ-]*|\d[\d,.]*\d|\d", sentence)
              if w not in names and w not in _COMMON}
    plain = " ".join(w for w in re.findall(r"[\w-]+", sentence) if w not in values and w not in names)
    return frozenset(content_tokens(plain)), frozenset(values)


def _conflict(quoted: str, names: list[str], docs: list[tuple[str, str]]) -> str | None:
    """A sentence elsewhere in the documents that says the same of the same names, otherwise."""
    said, value = _claim(quoted, names)
    if not names or len(said) < 2 or not value:
        return None
    for text, _ in docs:
        for line in re.split(r"(?<=[.!?])\s+|\n+", text):
            line = line.strip()
            if line == quoted.strip() or not all(_has(line, n) for n in names):
                continue
            other, other_value = _claim(line, names)
            if other == said and other_value and not other_value & value:
                return line
    return None


def _tables(docs: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """(header line, row line, doc name) of every comma or pipe table."""
    out = []
    for text, name in docs:
        lines = text.split("\n")
        for h in range(len(lines) - 1):
            sep = "|" if lines[h].strip().startswith("|") else ","
            if sep not in lines[h]:
                continue
            for r in range(h + 1, len(lines)):
                if sep not in lines[r] or not lines[r].strip():
                    break
                out.append((lines[h].strip(), lines[r].strip(), name))
    return out


def _cells(line: str) -> list[str]:
    s = line.strip().strip("|")
    return [c.strip() for c in (s.split("|") if "|" in line else s.split(","))]


def _search(st: State, query: str, docs_fn, models, need, info_out: dict | None = None):
    if st.searches >= MAX_SEARCHES:
        return None
    st.searches += 1
    st.queries.add(query)
    return _quote(query, docs_fn(query), models, need, info_out=info_out)


def _do(st: State, move: Move, docs_fn, models) -> None:
    """Execute one move on the state. Sets move.outcome and changes the state."""
    k = move.kind
    if k in ("search", "alt_search"):
        need = st.names if k == "search" else [n for n in st.names if _has(move.arg, n)]
        if k == "alt_search" and not need:
            need = st.names
        search_info: dict = {}
        got = _search(st, move.arg, docs_fn, models, need, info_out=search_info)
        if got is None:
            move.outcome = "fail: search budget spent"
            return
        if docs_fn.last_tables:
            st.tables_seen = True
        if not got:
            scored = search_info.get("scored") or ()
            threshold = search_info.get("threshold")
            if search_info.get("decision") == "ambiguous_candidates":
                move.outcome = (
                    "fail: conflicting candidate answers; "
                    "the verifier did not separate them")
            elif scored and threshold is not None and scored[0][0] < float(threshold):
                move.outcome = (
                    f"fail: best candidate probability {scored[0][0]:.3f} "
                    f"below threshold {float(threshold):.3f}")
            elif search_info.get("decision") == "passage_unanswerable":
                answerability = search_info.get("answerability") or {}
                move.outcome = (
                    "fail: passage answerability "
                    f"{float(answerability.get('probability', 0.0)):.3f} "
                    f"below threshold {float(answerability.get('threshold', 0.0)):.3f}")
            elif scored:
                move.outcome = ("fail: accepted quote does not hold the names "
                                "of the question")
            else:
                move.outcome = "fail: no quoted sentence holds the names of the question"
            if k == "search":
                st.missing.append("a sentence stating " + " ".join(st.names))
            return
        if len(got) > 1 and not _NESTED.search(st.question) and " and " not in st.question.lower() \
                and len({g[0] for g in got}) > 1 and any(_CODE.search(g[0]) or re.search(r"\d", g[0]) for g in got):
            st.ambiguous = [g[0] for g in got]
            move.outcome = "fail: two different quoted answers"
            return
        other = None if _NESTED.search(st.question) else _conflict(got[0][0], st.names, docs_fn.all_docs)
        if other:
            st.ambiguous = [got[0][0], other]
            move.outcome = "fail: two different quoted answers"
            return
        for sentence, name, _ in got[:1]:
            st.facts.append(Fact(sentence, name, move.id))
        move.outcome = "ok"
        if not _NESTED.search(st.question):
            st.answer = got[0][0]
        return

    if k == "follow":
        name = move.arg
        st.followed.add(name)
        got = _search(st, f"{st.question} {name}", docs_fn, models, [name])
        if got is None:
            move.outcome = "fail: search budget spent"
            return
        if not got:
            move.outcome = f"fail: no quoted sentence states {name}"
            st.missing.append(f"a sentence about {name}")
            return
        sentence, file, _ = got[0]
        prior = _tokens(st.question) | {w.lower() for f in st.facts for w in re.findall(r"\w+", f.text)}
        value = " ".join(w for m in _CAPRUN.finditer(sentence) for w in m.group().split()
                         if w.lower() not in prior and w not in _COMMON and w != name)
        if not value:
            move.outcome = "fail: second sentence states no new name"
            st.missing.append(f"the answer about {name}")
            return
        st.facts.append(Fact(sentence, file, move.id, value=value))
        st.answer = sentence
        move.outcome = "ok"
        return

    if k == "table":
        docs_fn(st.question)     # the table is searched with the question as asked
        for header, row, name in _tables(docs_fn.all_docs):
            cells, hcells = _cells(row), [h.lower() for h in _cells(header)]
            cols = [c for c in hcells[1:] if c and _has(st.question.lower(), c)]
            if cells and cells[0] == move.arg and cols and len(cells) > hcells.index(cols[0]):
                col = hcells.index(cols[0])
                st.facts.append(Fact(f"{header} / {row}", name, move.id, value=cells[col]))
                st.answer = row
                st.headline = cells[col]
                move.outcome = "ok"
                return
        move.outcome = "fail: no table row names the entity under a header of the question"
        return

    if k in ("compare", "compute"):
        values = []
        for entity in move.arg.split("|"):
            # an amount cue ("how much") lets the chooser read the sentence that states the amount
            query = f"how much is the {entity} {_nouns(st.question, st.names)}".strip() + "?"
            got = _search(st, query, docs_fn, models, [entity])
            if not got:
                move.outcome = f"fail: no quoted sentence states {entity}"
                st.missing.append(f"a value for {entity}")
                return
            nums = [(float(_NUMBER.search(s).group().replace(",", "")), s, f) for s, f, _ in got if _NUMBER.search(s)]
            if not nums:
                move.outcome = f"fail: quoted sentence about {entity} has no number"
                return
            values.append((entity, nums[0]))
        if k == "compare":
            (ea, (va, sa, fa)), (eb, (vb, sb, fb)) = values
            if va == vb:
                move.outcome = "fail: equal values"
                return
            more = bool(re.search(r"more|dearer|bigger|larger|higher", st.question, re.I))
            winner = ea if (va > vb) == more else eb
            st.facts += [Fact(sa, fa, move.id, value=str(va)), Fact(sb, fb, move.id, value=str(vb))]
            st.answer = winner
            st.headline = winner
        else:
            total = sum(v for _, (v, _, _) in values)
            expr = " + ".join(str(v).rstrip("0").rstrip(".") for _, (v, _, _) in values)
            for _, (v, s, f) in values:
                st.facts.append(Fact(s, f, move.id, value=str(v)))
            st.answer = f"{expr} = {total:g}"
            st.headline = f"{total:g} ({expr})"
        move.outcome = "ok"
        return

    if k == "parts":
        parts = [p.strip(" ?") for p in re.split(r"\s+and\s+", st.question, maxsplit=1, flags=re.I)]
        if len(parts) != 2:
            move.outcome = "fail: not two parts"
            return
        found = []
        for part in parts:
            got = _search(st, part + "?", docs_fn, models, [n for n in st.names if _has(part, n)])
            if not got:
                move.outcome = f"fail: part {part!r} has no quoted sentence"
                st.missing.append(part)
                return
            found.append(got[0])
        for sentence, file, _ in found:
            st.facts.append(Fact(sentence, file, move.id))
        st.answer = " ".join(s for s, _, _ in found)
        move.outcome = "ok"
        return

    if k == "ask":
        move.outcome = "ok"     # the step is the question to the user; the run ends
        return
    move.outcome = "ok"


def _nouns(question: str, names: list[str]) -> str:
    """The question's words that are neither names nor function or comparison words."""
    words = [w for w in re.findall(r"[\w-]+", question)
             if w not in names and w.lower() not in _FUNCTION and not _COMPARE.fullmatch(w)
             and w.lower() not in ("which", "more", "is", "expensive", "total", "sum", "how", "much")]
    return " ".join(dict.fromkeys(words))


# ---------- the loop ----------------------------------------------------------------------------

class _Docs:
    """`retrieve(query)` as a callable that remembers whether the last result had a table."""

    def __init__(self, retrieve):
        self.retrieve = retrieve
        self.last_tables = False
        self.all_docs: list[tuple[str, str]] = []
        self.sources: dict[str, str] = {}

    def __call__(self, query):
        got = list(self.retrieve(query))
        self.all_docs = got
        for text, name in got:
            self.sources.setdefault(name, text)
        self.last_tables = bool(_tables(got))
        return got


@dataclass
class Result:
    status: str                 # "done" | "ask" | "decline"
    value: str                  # the quoted reply, or the question to the user, or the reason
    state: State


def run(question: str, retrieve, models, picker=None, log=None, prior=None, lang: str = "en") -> Result:
    """Answer `question` with the loop. `retrieve(query)` -> [(text, file name)].
    `picker(state, legal_moves, prior_kind) -> (move, picker name)`; None means the rule order.
    `prior`: the move kinds of a similar checked plan (organ/grounded/loop_memory); a bias, not a script."""
    docs = _Docs(retrieve)
    st = State(question=question, names=_names(question, docs(question)))
    t0 = time.time()
    run_id = f"{time.time_ns()}"
    while True:
        cands = legal(st)
        if not cands:
            break
        before = st.summary()     # what the picker saw: logged before the move, so no outcome leaks in
        want = prior[len(st.moves)] if prior and len(st.moves) < len(prior) else None
        usable = [c for c in cands if c.kind not in LAST_RESORT] or cands
        move, source = (picker(st, usable, want) if picker and usable[0].kind not in LAST_RESORT
                        else (_rule_pick(usable, want), "rules"))
        move.picker = source
        st.moves.append(move)
        _do(st, move, docs, models)
        if log is not None:
            log({"run": run_id, "question": question, "step": len(st.moves) - 1, "state": before,
                 "legal": [(c.kind, c.arg) for c in cands], "chosen": [move.kind, move.arg],
                 "reason": move.reason, "picker": source, "outcome": move.outcome})
        if st.ambiguous or move.kind in LAST_RESORT or st.answer and (move.outcome == "ok") and not _open(st):
            break
        if move.outcome.startswith("fail") and len(st.moves) >= MAX_MOVES:
            break
    result = _finish(st, lang, sources=docs.sources)
    if log is not None:
        log({"run": run_id, "question": question, "final": result.status, "value": result.value,
             "seconds": round(time.time() - t0, 3), "moves": len(st.moves), "searches": st.searches})
    return result


_RULE_ORDER = ("search", "compare", "compute", "parts", "table", "follow", "alt_search", "ask", "decline")


def _rule_pick(cands: list[Move], want: str | None = None) -> Move:
    """Without trained weights: the plan's move if it is legal, else the earliest legal move in _RULE_ORDER."""
    for c in cands:
        if want and c.kind == want:
            return c
    for kind in _RULE_ORDER:
        for c in cands:
            if c.kind == kind:
                return c
    return cands[-1]


def _open(st: State) -> bool:
    """A nested question is answered only by a follow; other questions by their first checked fact."""
    return bool(_NESTED.search(st.question)) and not any(m.kind == "follow" and m.outcome == "ok" for m in st.moves)


def _finish(st: State, lang: str = "en", sources: dict[str, str] | None = None) -> Result:
    from organ.grounded.decision import (
        Citation, DerivedEvidence, DeterministicChecks, finalize,
    )
    if st.ambiguous and not st.answer:
        return Result("ask", "Which one do you mean? " + " / ".join(f"“{s}”" for s in st.ambiguous), st)
    if st.answer and not _open(st):
        evidence = []
        for f in st.facts:
            source = (sources or {}).get(f.doc)
            if source is not None:
                start = source.find(f.text)
                if start >= 0:
                    evidence.append(
                        Citation(f.doc, start, start + len(f.text), f.text))
                else:
                    evidence.append(Citation(f.doc, -1, -1, f.text))
            else:
                evidence.append(Citation(f.doc, -1, -1, f.text))
        lines = []
        seen = []
        for f in st.facts:
            if f.text not in seen:
                seen.append(f.text)
                lines.append(f"From {f.doc}: “{f.text}”")
        head = f"Answer: {st.headline}. " if st.headline else ""
        answer = st.headline or (evidence[0].quote if evidence else "")
        derived = (
            (DerivedEvidence(st.moves[-1].kind, tuple(f.text for f in st.facts),
                             st.headline),)
            if st.headline else ())
        decision = finalize(
            answer=answer,
            evidence=tuple(evidence),
            derived_evidence=derived,
            checks=DeterministicChecks(
                evidence_visible=bool(evidence),
                quote_valid=all(c.start >= 0 for c in evidence),
                answer_in_quote=bool(derived) or any(answer in c.quote for c in evidence),
            ),
            sources=sources,
            trace_id=f"loop:{len(st.moves)}",
        )
        if not decision.supported:
            from core_py.voice_lines import say
            return Result("decline", say({"ask": st.question}, "grounded.none", lang=lang), st)
        return Result("done", head + " ".join(lines), st)
    from core_py.voice_lines import say
    return Result("decline", say({"ask": st.question}, "grounded.none", lang=lang), st)




def _journal(log_dir: str | None):
    """A writer that appends each step as one JSON line to <log_dir>/steps.jsonl. None when off."""
    if not log_dir:
        return None
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    path = Path(log_dir) / "steps.jsonl"

    def write(row: dict) -> None:
        with path.open("a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return write


def docs_answer(question: str, retrieve_query, models, log_dir: str | None = None, lang: str = "en") -> dict:
    """The docs tool's answer shape (as organ/grounded/engine.from_spans): status "done" with the
    quoted reply, or "abstain" with the reason in value. `retrieve_query(q)` -> [(text, name)]."""
    from organ.grounded.loop_picker import picker_from
    from organ.grounded import loop_memory
    picker = picker_from() if os.environ.get("REBAR_LOOP_PICKER") == "model" else None
    prior = loop_memory.prior(question) if os.environ.get("REBAR_LOOP_PLANS_USE", "1") == "1" else None
    res = run(question, retrieve_query, models, picker=picker, prior=prior, lang=lang,
              log=_journal(log_dir) or (lambda row: observe.record("loop-steps", row, "docs")))
    # a checked success: the kinds of the moves that passed their check (a reopened, failed move
    # is not part of the plan that worked)
    if res.status == "done" and os.environ.get("REBAR_LOOP_PLANS_WRITE", "1") == "1":
        loop_memory.record(question, [m.kind for m in res.state.moves if m.outcome == "ok"])
    base = {"tool": "docs", "action": "query", "grounded": res.status, "value": res.value,
            "loop": {"picker": "model" if picker else "rules", "prior": prior, "moves": len(res.state.moves),
                     "searches": res.state.searches}}
    if res.status != "done":
        return base | {"status": "abstain"}
    files = list(dict.fromkeys(f.doc for f in res.state.facts))
    return base | {"status": "done", "source": ", ".join(files), "source_text": res.state.facts[0].text,
                   "evidence": [{"text": f.text, "file": f.doc} for f in res.state.facts]}
