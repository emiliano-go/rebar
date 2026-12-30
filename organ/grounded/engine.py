"""Document questions inside the engine: the retrieved passages go through the quoting loop."""
from __future__ import annotations

import re
from functools import lru_cache

from organ.grounded.evidence import missing_anchors
from organ.grounded.reply import respond


_ANCHOR = re.compile(r"""["“']([^"”']{2,60})["”']|\b([A-Za-z]+(?:_[A-Za-z0-9]+)+|[a-z]+[A-Z]\w*|[A-Za-z]*\d[\w-]*|[A-ZÀ-Ý][\wÀ-ÿ-]+)""")
_OPENERS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "was", "were", "do",
            "does", "did", "can", "could", "will", "would", "should", "the", "a", "an", "tell", "list", "show", "give",
            "qué", "cuál", "quién", "cuándo", "dónde", "cómo", "cuánto", "cuánta", "cuántos", "cuántas", "el", "la"}

_RELATION_GROUPS = (
    {"father", "mother", "parent", "parents", "son", "daughter", "child",
     "children", "begat", "begot", "brother", "sister", "wife", "husband",
     "spouse", "married", "marry"},
    {"kill", "killed", "kills", "killing", "death", "died", "dead", "slain",
     "slew", "slay"},
    {"build", "built", "builds", "building", "make", "made", "makes",
     "create", "created", "creation"},
    {"give", "gave", "gives", "giving", "gift", "gifts"},
    {"teach", "taught", "teaches", "teaching", "teacher", "disciples",
     "disciple", "followers", "follower"},
)


def deterministic_expansions(question: str) -> list[str]:
    """A small, corpus-neutral lexical expansion; no learned query rewrite."""
    words = re.findall(r"[a-z0-9]+", question.lower())
    if not words:
        return []
    related = []
    for group in _RELATION_GROUPS:
        if any(word in group for word in words):
            related.extend(sorted(group - set(words)))
    if not related:
        return []
    query = " ".join(dict.fromkeys(words + related))
    names = anchors(question)
    if names:
        return [f"{names} {' '.join(dict.fromkeys(related))}", query]
    return [query]


def anchors(question: str) -> str:
    """The names, codes and quoted words of a question: what tells one passage from a thousand
    alike. Ranked with the common words around them, they are drowned."""
    found = [a or b for a, b in _ANCHOR.findall(question)]
    return " ".join(dict.fromkeys(w for w in found if w.lower() not in _OPENERS))


def _rrf(groups, k: int) -> list:
    fused: dict = {}
    for ranked in groups:
        for rank, pair in enumerate(dict.fromkeys(ranked)):
            fused[pair] = fused.get(pair, 0.0) + 1.0 / (60 + rank + 1)
    return [pair for pair, _ in sorted(fused.items(), key=lambda kv: -kv[1])][:2 * k]


def retrieve_hits(question: str, search, k: int = 8, concept=None, expand=None) -> list:
    """Retrieve ranked channel EvidenceHits while preserving source ranks.

    Every channel produces common hits with query/channel/rank/provenance.
    Deduplication is by stable passage identity; RRF fuses all channel ranks.
    """
    from organ.grounded.evidence_hit import make_hit, passage_identity

    names = anchors(question)
    channel_k = max(int(k), 16)
    extra = []
    for query in deterministic_expansions(question):
        if query and query not in (question, names) and query not in extra:
            extra.append(query)
    if expand is not None:
        for item in expand(question) or ():
            query = str(item).strip()
            if query and query not in (question, names) and query not in extra:
                extra.append(query)
    channels = []
    if names:
        channels.append(("anchors", names, search(names, channel_k // 2)))
    channels.append(("question", question, search(question, channel_k)))
    for i, query in enumerate(extra):
        channels.append((f"expansion:{i}", query, search(query, channel_k)))
    if concept is not None:
        channels.append(("concept", question, concept(question, channel_k)))
    if concept is None and not extra:
        hits = []
        seen = set()
        for channel, query, got in channels:
            for rank, (text, name) in enumerate(got):
                pid = passage_identity(name, "", text)
                if pid in seen:
                    continue
                seen.add(pid)
                hits.append(make_hit(document_id=name, text=text, query=query,
                                     channel=channel, rank=rank,
                                     provenance=({"channel": channel, "query": query,
                                                  "rank": rank, "source": name},)))
        return hits
    fused: dict[str, dict] = {}
    for channel, query, got in channels:
        seen = set()
        for rank, (text, name) in enumerate(got):
            pid = passage_identity(name, "", text)
            if pid in seen:
                continue
            seen.add(pid)
            item = fused.get(pid)
            entry = {"channel": channel, "query": query, "rank": rank, "source": name}
            if item is None:
                fused[pid] = {
                    "hit": make_hit(document_id=name, text=text, query=query,
                                    channel=channel, rank=rank,
                                    provenance=(entry,)),
                    "score": 1.0 / (60 + rank + 1),
                    "provenance": [entry],
                }
            else:
                item["score"] += 1.0 / (60 + rank + 1)
                item["provenance"].append(entry)
    ordered = sorted(fused.values(), key=lambda item: -item["score"])[:2 * max(k, channel_k)]
    out = []
    for item in ordered:
        hit = item["hit"]
        out.append(make_hit(document_id=hit.document_id, text=hit.text,
                            query=hit.query, channel=hit.channel, rank=hit.rank,
                            score=float(item["score"]), section_id=hit.section_id,
                            provenance=tuple(item["provenance"]),
                            offsets=hit.offsets, visibility=hit.visibility))
    return out


def retrieve(question: str, search, k: int = 8, concept=None, expand=None) -> list:
    """`search(query, k)` for the question, and again for its anchors; anchored hits first.

    With `concept(query, k)` (organ/grounded/concept.py: nearest neighbours of the meaning), the
    channels are merged by reciprocal rank fusion: a passage ranked well by either one is kept.
    `expand(question)` may return extra queries from a learned rewriter; every distinct query is
    searched and fused by the same rule instead of adding a second answer path.
    """
    return [(hit.text, hit.document_id)
            for hit in retrieve_hits(question, search, k=k, concept=concept, expand=expand)]


@lru_cache(maxsize=1)
def _models():
    from model.rust_encoder import MODELS, Ranker, Reader, shared
    from organ.grounded.choose import VERIFIER
    return shared(Reader, MODELS / "reader"), shared(Ranker, MODELS / "ranker"), shared(Ranker, VERIFIER)


def from_spans(question: str, spans: list[tuple[str, str]], lang: str = "en") -> dict:
    """`spans` is the retriever's [(section text with a "### name" header, file name)].
    The result is the docs tool's answer shape; "abstain" when no sentence states it."""
    docs, names = [], []
    for text, name in spans:
        body = text.split("\n", 1)[1] if text.startswith("###") and "\n" in text else text
        if _context_map_body(body):
            continue
        if body.strip():
            docs.append(body)
            names.append(name)
    why: dict = {}
    if docs:
        reply, status = respond(question, docs, names, *_models(), lang=lang, lead=False, why=why)
    else:
        reply, status = "", "declined"
        why["stage"] = "no_documents"
    named = [(d, n) for d, n in zip(docs, names) if n in reply or n[:1].upper() + n[1:] in reply]
    said = [" ".join(q.split()) for q in re.findall(r"“(.+?)”", reply, re.S)]
    # what was quoted, not every passage of the same file
    used = [(d, n) for d, n in named if any(q in " ".join(d.split()) for q in said)] or named
    out = {"tool": "docs", "action": "query", "grounded": status, "value": reply, "why": why}
    if status == "declined":
        return out | {"status": "abstain"}
    return out | {"status": "done", "source": ", ".join(dict.fromkeys(n for _, n in used)), "source_text": used[0][0] if used else "",
                  "evidence": [{"text": d, "file": n} for d, n in used]}


def _context_map_body(body: str) -> bool:
    """Generated document-map/context-package text is not source evidence."""
    text = body.lstrip()
    if not text:
        return False
    if text.startswith((
            "Document map\n", "Document map\r\n", "The last paragraph begins:",
            "The first sentence is:", "The last sentence is:")):
        return True
    return ("Document scan:" in body
            and ("Document map" in body or "short label" in body.lower()))


def _decline(question: str, lang: str) -> dict:
    from core_py.voice_lines import say
    return {"tool": "docs", "action": "query", "grounded": "declined", "status": "abstain",
            "value": say({"ask": question}, "grounded.none", lang=lang)}


KEEP = 3     # passages an unanswered round hands on to the next


def _merged(windows):
    """Windows of one file that share a paragraph, joined, so no line is judged twice."""
    blocks = []                                     # [name, paragraphs]
    for text, name in windows:
        new = text.split("\n\n")
        for block in [b for b in blocks if b[0] == name and set(b[1]) & set(new)]:
            blocks.remove(block)
            old = block[1]
            # in file order: the one that starts first leads
            first, second = (old, new) if new[0] in old else (new, old)
            new = first + [p for p in second if p not in first]
        blocks.append([name, new])
    return [("\n\n".join(paragraphs), name) for name, paragraphs in blocks]


def answer_question(question: str, search, concept=None, lang: str = "en", expand=None,
                    reading: dict | None = None, widen=None) -> dict:
    """The document answer for a question: retrieve by words and by meaning, then quote.
    REBAR_LOOP=1 enables the looped document graph (organ/grounded/loop.py); default is one pass.

    `reading` is the turn's record of rounds: {"judged": set of passage ids}. A round reads that many
    passages deeper, judges only those not judged before, and writes back "new" (how many), "status"
    and "why". Nothing new means retrieval has nothing more to offer."""
    import os
    if os.environ.get("REBAR_LOOP", "0") == "1":
        from organ.grounded.loop import docs_answer
        return docs_answer(question, lambda q: retrieve(q, search, concept=concept), _models(), lang=lang)
    judged = reading["judged"] if reading is not None else set()
    hits = retrieve_hits(question, search, k=8 + len(judged), concept=concept, expand=expand)
    from organ.grounded.evidence_graph import EvidenceGraph
    graph = EvidenceGraph.from_hits(hits)
    fresh = [hit for hit in graph.expand(hits) if hit.passage_id not in judged]
    spans = [(hit.text, hit.document_id) for hit in fresh]
    if reading is None:
        return from_spans(question, spans, lang=lang)
    judged.update(hit.passage_id for hit in fresh)
    reading["new"] = len(fresh)
    if not fresh:
        reading["status"], reading["why"] = "abstain", {"stage": "nothing_new"}
        return _decline(question, lang)
    # the inner loop: the same passages, read another way before the round is given up
    pool = spans + [tuple(x) for x in reading.get("kept", ())]    # with the best of earlier rounds
    tries, out, off = [], None, False

    def attempt(way, read):
        nonlocal out, off
        read = list(dict.fromkeys(read))
        out = from_spans(question, read, lang=lang)
        tries.append({"way": way, "status": out["status"], "why": out.get("why")})
        off = off or (out.get("why") or {}).get("stage") == "subject"
        return out["status"] == "done"

    def on_subject(read):
        return [(t, n) for t, n in read if not missing_anchors(question, n + "\n" + t)]

    done = attempt("alone", pool)
    if not done and off and on_subject(pool):       # it quoted something else: without those
        done = attempt("on subject", on_subject(pool))
    if not done and widen is not None:
        wide = _merged([(widen(text, name), name) for text, name in pool])
        if wide := (on_subject(wide) if off else wide):
            done = attempt("in context", wide)
    # carried to the next round: what this one scored highest, about what was asked
    scored = sorted((out.get("why") or {}).get("sentences", ()), key=lambda s: -s["p"])
    carried = [next((t, n) for t, n in pool if s["text"] in t)
               for s in scored if any(s["text"] in t for t, _ in pool)]
    reading["kept"] = on_subject(list(dict.fromkeys(carried)))[:KEEP]
    reading["status"], reading["why"] = out["status"], {"tries": tries}
    return out
