"""Concise memory answers: retrieve a fact, extract a short span, cite it.

Pipeline over a memory document (the text an official MemoryAPI backend
returns, decoded if it is a fact payload):

1. split the memory into sentences;
2. retrieve: lexical BM25 over sentences, keep the top ``k``;
3. extract: the extractive reader (``deepset/roberta-base-squad2``, local
   cache only) reads the top sentences with first person reworded, and only
   spans that occur verbatim in the source sentence are accepted;
4. abstain when no candidate clears the reader margin threshold.

The answer is the span plus a short quote of its source sentence, so it is
both concise and checkable.  Every stage is recorded in ``stages`` so a
failure can be attributed to retrieval, extraction or phrasing.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

try:
    from organ.consumer import answer_shape
except ImportError:
    import answer_shape

STOP = frozenset("""a an the is are was were be been am do does did of to in on at
for from by with and or what which who whom whose when where why how is it its
this that these those my me i you your we our us he she his her they them their
there here can could would should will shall may might must have has had get got
tell know please about any some much many""".split())

MAX_ANSWER_CHARS = 300
MAX_QUOTE_CHARS = 180
READER_MODEL = "deepset/roberta-base-squad2"
ABSTAIN_MARGIN = 0.0
# below this cross-encoder score the sentence does not answer the question: abstain.
# Set on eval/memory_dev (dev split), where each question is also asked with its fact withheld.
MIN_LOGIT = float(os.environ.get("REBAR_MEMORY_MIN_LOGIT", "0"))
POOL = 30           # sentences the cross-encoder reorders before the best k are read


@dataclass
class Candidate:
    sentence_index: int
    sentence: str
    span: str
    margin: float
    retrieval_score: float


@dataclass
class Result:
    answer: str
    abstained: bool
    best: Candidate | None
    candidates: list[Candidate] = field(default_factory=list)
    stages: dict = field(default_factory=dict)


def tokens(text: str) -> list[str]:
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP:
            continue
        # light stemming: plural and -ing/-ed endings
        for suffix in ("ing", "ed", "es", "s"):
            if len(word) > len(suffix) + 2 and word.endswith(suffix):
                word = word[: -len(suffix)]
                break
        out.append(word)
    return out


def split_sentences(doc: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", doc)
    return [p.strip() for p in parts if p and p.strip()]


def bm25_rank(question: str, sentences: list[str], k1=1.5, b=0.75):
    """(score, index) pairs, best first, lexical BM25 over sentences."""
    docs = [tokens(s) for s in sentences]
    n = len(docs)
    if not n:
        return []
    avgdl = sum(len(d) for d in docs) / n or 1.0
    df: dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    q = set(tokens(question))
    scored = []
    for i, d in enumerate(docs):
        if not d:
            continue
        tf: dict[str, int] = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in q:
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            f = tf[w]
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
        if s > 0:
            scored.append((s, i))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored


def _third_person(text: str) -> str:
    # Same rewording the graph memory reader uses (api_graph_memory.third_person).
    try:
        from tool_system.api_graph_memory import third_person
    except ImportError:
        from api_graph_memory import third_person
    return third_person(text)


def decode(doc: str) -> str:
    try:
        from organ.consumer.fact_payload import decode as _d, is_payload
    except ImportError:
        from fact_payload import decode as _d, is_payload
    return _d(doc) if is_payload(doc) else doc


def _quote(sentence: str) -> str:
    s = re.sub(r"\s+", " ", sentence).strip()
    return s if len(s) <= MAX_QUOTE_CHARS else s[: MAX_QUOTE_CHARS - 3].rstrip() + "..."


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedder():
    """The cached MiniLM sentence encoder (mean pooling, L2 normalised)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(EMBED_MODEL, local_files_only=True).eval()

    def embed(texts):
        with torch.no_grad():
            enc = tok(list(texts), padding=True, truncation=True, max_length=256,
                      return_tensors="pt")
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return torch.nn.functional.normalize(vec, dim=-1).numpy()
    return embed


_DOC_CACHE: dict = {}


def _doc_matrix(sentences, embed):
    """Sentence embeddings, computed once per distinct memory document."""
    import hashlib
    key = hashlib.sha1("\n".join(sentences).encode("utf-8")).hexdigest()
    if key not in _DOC_CACHE:
        _DOC_CACHE[key] = embed(sentences)
    return _DOC_CACHE[key]


def hybrid_rank(question, sentences, embed=None, w_dense=0.5):
    """(score, index) best first: max-normalised BM25 blended with MiniLM cosine."""
    bm = dict((i, s) for s, i in bm25_rank(question, sentences))
    top_bm = max(bm.values()) if bm else 1.0
    scores = {i: (1 - w_dense) * (v / top_bm) for i, v in bm.items()} if embed is None else {}
    if embed is not None and sentences:
        import numpy as np
        mat = _doc_matrix(sentences, embed)
        q = embed([question])[0]
        cos = mat @ q
        lo, hi = float(cos.min()), float(cos.max())
        span = (hi - lo) or 1.0
        for i in range(len(sentences)):
            d = (float(cos[i]) - lo) / span
            scores[i] = (1 - w_dense) * (bm.get(i, 0.0) / top_bm) + w_dense * d
        del np
    ranked = sorted(((v, i) for i, v in scores.items() if v > 0), key=lambda t: (-t[0], t[1]))
    return ranked


def answer(question: str, doc: str, reader, k: int = 6,
           abstain_margin: float = ABSTAIN_MARGIN, embed=None, ranker=None) -> Result:
    """Answer ``question`` from ``doc`` with a short cited span, or abstain."""
    stages: dict = {}
    # what to find, without the instructions on how to write it: those go to answer_shape only
    core = answer_shape.strip_format(question)
    stages["question"] = core
    text = decode(doc or "")
    sentences = split_sentences(text)
    stages["sentences"] = len(sentences)
    ranked = hybrid_rank(core, sentences, embed) if embed is not None \
        else bm25_rank(core, sentences)
    logits: dict[int, float] = {}
    if ranker is not None and ranked:
        # cheap retrieval proposes, the cross-encoder orders
        pool = ranked[:POOL]
        logits = dict(zip((i for _s, i in pool), ranker(core, [sentences[i] for _s, i in pool])))
        ranked = sorted(pool, key=lambda t: -logits[t[1]])
    top = ranked[:k]
    stages["retrieved"] = [i for _s, i in top]
    stages["contexts"] = [sentences[i] for _s, i in top]
    if not top:
        stages["reason"] = "no_retrieval"
        return Result("", True, None, [], stages)
    contexts = [sentences[i] for _s, i in top]
    asked = answer_shape.kind(question)
    # a written form the question names (a clock time, a sorted list) is read by code from the
    # best-ranked sentence that states it
    for score, idx in top if ranker is not None else []:
        if logits[idx] < MIN_LOGIT:
            break
        value = answer_shape.shaped(question, sentences[idx])
        if value:
            best = Candidate(idx, sentences[idx], value, logits[idx], score)
            stages["reason"] = "shaped"
            return Result(f'{value}. Source: "{_quote(best.sentence)}"', False, best, [best], stages)
    spans = reader(_third_person(core), [_third_person(c) for c in contexts])
    cands = []
    for (score, idx), sent, got in zip(top, contexts, spans):
        if got is None or not got.text or got.text not in sentences[idx]:
            continue
        cands.append(Candidate(idx, sent, got.text, got.margin, score))
    # a span of the asked kind goes before a more confident one of another kind
    cands.sort(key=lambda c: (not answer_shape.holds(asked, c.span), -c.margin))
    stages["extracted"] = [(c.sentence_index, c.span, round(c.margin, 3)) for c in cands]
    if not cands or cands[0].margin <= abstain_margin:
        stages["reason"] = "below_margin" if cands else "no_span"
        return Result("", True, cands[0] if cands else None, cands, stages)
    best = cands[0]
    if ranker is not None and logits[best.sentence_index] < MIN_LOGIT:
        stages["reason"] = "weak_evidence"
        return Result("", True, best, cands, stages)
    text_out = f'{best.span}. Source: "{_quote(best.sentence)}"'
    if len(text_out) > MAX_ANSWER_CHARS:
        text_out = best.span[:MAX_ANSWER_CHARS]
    stages["reason"] = "answered"
    return Result(text_out, False, best, cands, stages)


def load_ranker():
    """The cross-encoder the grounded chooser uses; a missing model raises."""
    from model.rust_encoder import MODELS, Ranker
    return Ranker(MODELS / "ranker")


def load_reader():
    """The cached extractive reader; a missing model raises, it is never skipped."""
    try:
        from model.qa import load_qa
    except ImportError:
        from model.qa import load_qa  # noqa: F401  (same path; kept for clarity)
    model = load_qa(READER_MODEL)

    def read(question, contexts):
        return model.answer(question, contexts)
    return read
