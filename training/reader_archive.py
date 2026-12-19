"""Mine the owner archive into verifier-approved QA pairs (reader-data phase 1).

The archive is the only large in-domain source on this machine, and its
content is private. Two rules follow from that and are enforced here rather
than documented and hoped for:

* **Local only.** Mined pairs are written under a scratch root outside every
  git worktree (`--out` is refused when a `.git` sits above it). Only counts,
  hashes and rejection reasons are safe to quote in a report.
* **Precision first.** A candidate is kept only when three independent checks
  agree: the answer is a verbatim span of the cited section, the question is
  specific enough that archive retrieval puts the source document in its
  top-k, and the pair is neither an exact nor a near duplicate of one already
  kept, nor contaminated by LongMemEval. The verifier is the product here;
  the extractor is allowed to be dumb because the verifier is not.

The extractor reads prose, not code: it tracks markdown fences and refuses
list items, code lines and link-only answers. Definitions, heading blocks,
key/value lines and explicit Q/A blocks are the four patterns, and each kept
pair records which one produced it so the audit can be read per pattern.
"""

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_splits as S  # noqa: E402

#: Scratch root for everything that contains owner text. Outside the repo.
DEFAULT_ROOT = os.environ.get("READER_DATA_ROOT",
                              "/data/agent-work/tmp/reader-data")
MAX_ANSWER = 240
MIN_ANSWER_WORDS = 2
MAX_QUESTION_WORDS = 16
ROUNDTRIP_K = 10
NEAR_DUP_JACCARD = 0.8

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_KV = re.compile(r"^([A-Za-z][A-Za-z0-9 ._/+-]{2,60}):\s+(\S.*)$")
_DEF = re.compile(r"^([A-Z][A-Za-z0-9 ._/+-]{2,60}?)\s+(?:is|are|means|refers to)\s+(\S.*)$")
_QA_Q = re.compile(r"^(?:Q|Question)\s*:\s*(.+)$", re.I)
_QA_A = re.compile(r"^(?:A|Answer)\s*:\s*(.+)$", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_ALPHA = re.compile(r"[A-Za-z]")
_CODEY = re.compile(r"[{}<>=$`|]|https?://|\]\(|::|;\s*$|^\s*[-*]\s")
_GENERIC = frozenset("""
next see also references reference license changelog contents table of
introduction intro overview appendix notes todo example examples output
index summary conclusion
""".split())
_ANAPHORA = frozenset("""
this these those it they them their both each such that which he she his her
""".split())
_META = ("let's", "lets ", "we ", "you can", "combine", "walk through",
         "should ", "will need", "see the")
_LEAD_OK = frozenset("""a an the one two three four five six seven eight nine
ten some many no not never always""".split())
_WH = frozenset("what how why when where which who whom whose".split())
_CLAUSE = frozenset("""
is are was were be been has have had do does did can will would should captures
gets makes uses adds removes
""".split())
_IMPERATIVE = frozenset("""
install configure use run create add remove build test deploy set up update
enable disable migrate generate inspect view query export import
""".split())


def local_root():
    """The scratch root, refusing one inside a git worktree."""
    assert_local(DEFAULT_ROOT)
    return DEFAULT_ROOT


def assert_local(path):
    """Refuse to write owner-derived text inside any git worktree."""
    probe = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(probe, ".git")):
            raise ValueError("refusing to write owner-derived data inside a "
                             "git worktree: %s" % path)
        parent = os.path.dirname(probe)
        if parent == probe:
            return path
        probe = parent


def _clean(text):
    return " ".join(str(text or "").split())


def _words(text):
    return S.tokens(text)


def _alpha_share(text):
    if not text:
        return 0.0
    return sum(1 for c in text if c.isalpha()) / len(text)


def _trim_answer(line):
    """The first sentence of a prose line, capped, or None when it is not prose."""
    text = _clean(line).strip("-* \t")
    if not text:
        return None
    parts = _SENTENCE.split(text, maxsplit=1)
    answer = parts[0]
    if len(answer) > MAX_ANSWER:
        return None
    return answer.strip().rstrip(":;,")


def _acceptable_answer(answer, framed=False):
    if not answer or len(answer) < 4 or len(answer) > MAX_ANSWER:
        return False
    words = _words(answer)
    if len(words) < MIN_ANSWER_WORDS:
        return False
    # A fragment with no closing punctuation and few words is usually a
    # sentence that a code block or list interrupted ("The key command").
    # Precision-first: keep only answers that look finished, unless the
    # question already names the field (`Owner: Emiliano Gonzalez`).
    if not framed and not answer.endswith((".", "!", "?", ")")) and len(words) < 8:
        return False
    # An answer that opens with a pronoun points at a sentence we did not
    # keep; the pair would read as a non-sequitur.
    if words[0] in _ANAPHORA:
        return False
    low = answer.lower()
    if any(marker in low for marker in _META):
        return False
    if "*" in answer or ":" in answer:
        return False
    # Lowercase openings are continuations ("easier to ingest ...") or code
    # ("app.add_middleware(...)"), not a standalone answer, unless the first
    # word is an article or a number ("a small gadget", "two databases").
    if answer[0].islower() and words[0] not in _LEAD_OK:
        return False
    if "(" in answer and ")" in answer and " (" not in answer:
        return False
    if _CODEY.search(answer) or _alpha_share(answer) < 0.45:
        return False
    if answer.lower() in ("none", "n/a", "todo", "tbd", "see above"):
        return False
    return True


def _heading_question(heading):
    title = _clean(heading).strip("#: ")
    title = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", title)
    title = re.sub(r"^step\s+\d+\s*[:.)-]\s*", "", title, flags=re.I)
    if not title or title.lower() in _GENERIC or ":" in title:
        return None
    if any(c in title for c in "&`()/|[]{}"):
        return None
    words = _words(title)
    if words and words[0] in _WH:
        # Already a question; only its punctuation may be missing.
        return title if title.endswith("?") else title + "?"
    if words and words[0].endswith("ing") and words[0] not in ("thing", "string"):
        return None  # a gerund heading is a procedure, not a fact
    if len(words) > 4 and any(w in _CLAUSE for w in words):
        return None  # a clause heading is not a noun phrase
    # Title Case headings read as a question only after flattening; acronyms
    # and identifiers with digits keep their case.
    title = " ".join(w if (w.isupper() or any(c.isdigit() for c in w))
                     else w.lower() for w in title.split())
    if len(_words(title)) > MAX_QUESTION_WORDS:
        return None
    if title.endswith("?"):
        return title
    first = _words(title)[0] if _words(title) else ""
    if first in _IMPERATIVE:
        return "How do I %s%s?" % (title[0].lower(), title[1:])
    # Only a normal sentence word is lowercased after "What is"; "API" and
    # "SQLite" keep their case.
    if len(title) > 1 and title[1].islower():
        title = title[0].lower() + title[1:]
    return "What is %s?" % title


def _embed(title):
    """A title inside a question: lowercase a sentence word, keep acronyms."""
    title = _clean(title)
    if len(title) > 1 and title[1].islower():
        return title[0].lower() + title[1:]
    return title


def _question_ok(question):
    words = _words(question)
    if len(words) < 2 or len(words) > MAX_QUESTION_WORDS:
        return False
    if question.lower() in ("what is this?", "what is it?", "what is that?"):
        return False
    return bool(_ALPHA.search(question))


def candidates(segment):
    """Extract candidate (question, answer, pattern) triples from one section.

    `segment` is a dict with doc_id/version/section/text. Order is stable so
    a run is reproducible; the caller verifies each candidate independently.
    """
    text = segment.get("text") or ""
    out = []
    in_fence = False
    heading = None
    pending_q = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```") or line.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence or not line:
            continue
        if raw.startswith(("    ", "\t")):
            continue
        match = _HEADING.match(line)
        if match:
            heading = match.group(2)
            continue
        match = _QA_Q.match(line)
        if match:
            pending_q = _clean(match.group(1))
            continue
        match = _QA_A.match(line)
        if match and pending_q:
            answer = _trim_answer(match.group(1))
            if _question_ok(pending_q) and _acceptable_answer(answer):
                out.append((pending_q, answer, "qa"))
            pending_q = None
            continue
        if heading:
            if re.match(r"^(?:[-*+]|\d+[.)])\s|^[|>]", line):
                continue  # keep waiting for the first prose line
            answer = _trim_answer(line)
            question = _heading_question(heading)
            if question and _acceptable_answer(answer):
                out.append((question, answer, "heading"))
            heading = None
            continue
        match = _DEF.match(line)
        if match:
            subject, answer = _clean(match.group(1)), _trim_answer(match.group(2))
            question = "What is %s?" % _embed(subject)
            if _question_ok(question) and _acceptable_answer(answer):
                out.append((question, answer, "definition"))
                continue
        match = _KV.match(line)
        if match:
            key, answer = _clean(match.group(1)), _trim_answer(match.group(2))
            question = "What is %s?" % _embed(key)
            if (len(_words(key)) <= 6 and _question_ok(question)
                    and _acceptable_answer(answer, framed=True)):
                out.append((question, answer, "keyvalue"))
    return out


def segment_rows(organ, limit=None):
    """Fetch archive sections as dicts; binary/empty sections are skipped."""
    refs = organ.sections()
    if limit:
        refs = refs[:limit]
    for ref in refs:
        raw = organ.fetch_bytes(ref["doc_id"], ref["version"],
                                ref["start"], ref["end"])
        text = raw.decode("utf-8", "ignore")
        if not text or "\x00" in text or text.count("\ufffd") > len(text) // 20:
            continue
        yield {"doc_id": ref["doc_id"], "version": ref["version"],
               "section": ref.get("section", ""), "text": text}


def _near_dup(key, kept):
    """Whether a pair is a near duplicate of one already kept.

    Two measures, because pairs are short. Shingle Jaccard catches a copied
    passage with a few words changed; token-set Jaccard catches a reworded
    question over the same answer, which shingles miss when an inserted word
    shifts every window. Either one crossing the threshold is enough: a false
    rejection costs one pair, a false keep puts the test document in training.
    """
    grams = S.shingles(_words(key))
    words = set(_words(key))
    for other in kept.get("near", ()):
        if grams:
            union = grams | other["grams"]
            if union and len(grams & other["grams"]) / len(union) >= NEAR_DUP_JACCARD:
                return True
        union = words | other["words"]
        if union and len(words & other["words"]) / len(union) >= NEAR_DUP_JACCARD:
            return True
    return False


class Deduper:
    """Exact and shingle-Jaccard near-duplicate refusal over kept pairs."""

    def __init__(self):
        self.exact = set()
        self.near = []

    def seen(self, question, answer):
        key = S.normalise(question) + "\0" + S.normalise(answer)
        if key in self.exact:
            return "duplicate_exact"
        if _near_dup(key, {"near": self.near}):
            return "duplicate_near"
        return None

    def add(self, question, answer):
        key = S.normalise(question) + "\0" + S.normalise(answer)
        self.exact.add(key)
        self.near.append({"grams": S.shingles(_words(key)),
                          "words": set(_words(key))})


def verify(candidate, segment, organ, leak, deduper, roundtrip_k=ROUNDTRIP_K):
    """The three-way check. Returns (verdict dict, pair dict or None).

    A candidate is kept only when every check passes; the verdict always says
    which check refused it, so a mining run can be audited by its rejection
    histogram instead of by re-reading every pair.
    """
    question, answer, pattern = candidate
    verdict = {"pattern": pattern, "ok": False, "reason": None,
               "roundtrip_rank": None}
    text = segment.get("text") or ""
    low = S.normalise(text)
    if S.normalise(answer) not in low:
        verdict["reason"] = "answer_not_in_context"
        return verdict, None
    reasons = leak.check(question, answer)
    if reasons:
        verdict["reason"] = "lme_leak:" + ",".join(reasons)
        return verdict, None
    dup = deduper.seen(question, answer)
    if dup:
        verdict["reason"] = dup
        return verdict, None
    hits = organ.search_hits(question, k=roundtrip_k)
    rank = None
    for index, hit in enumerate(hits, 1):
        if hit.get("doc_id") == segment["doc_id"]:
            rank = index
            break
    verdict["roundtrip_rank"] = rank
    if rank is None:
        verdict["reason"] = "roundtrip_miss"
        return verdict, None
    deduper.add(question, answer)
    verdict["ok"] = True
    pair = {
        "doc_id": segment["doc_id"],
        "version": segment.get("version"),
        "section": segment.get("section", ""),
        "section_start": text.lower().find(answer.lower()),
        # The section text is kept because the reranker needs a positive
        # passage, and this file never leaves the machine.
        "positive": text,
        "pattern": pattern,
        "question": question,
        "answer": answer,
        "answer_in_context": True,
        "roundtrip_rank": rank,
        "question_sha256": hashlib.sha256(
            S.normalise(question).encode()).hexdigest(),
        "answer_sha256": hashlib.sha256(
            S.normalise(answer).encode()).hexdigest(),
    }
    return verdict, pair


def mine(organ, leak, limit=None, roundtrip_k=ROUNDTRIP_K, keep=0):
    """Mine, verify and count. Stops after `keep` pairs when keep > 0."""
    pairs, stats = [], {"sections": 0, "candidates": 0, "kept": 0,
                        "reasons": {}, "patterns": {}}
    deduper = Deduper()
    for segment in segment_rows(organ, limit=limit):
        stats["sections"] += 1
        for candidate in candidates(segment):
            stats["candidates"] += 1
            verdict, pair = verify(candidate, segment, organ, leak, deduper,
                                   roundtrip_k=roundtrip_k)
            if pair is None:
                stats["reasons"][verdict["reason"]] = \
                    stats["reasons"].get(verdict["reason"], 0) + 1
                continue
            pairs.append(pair)
            stats["kept"] += 1
            stats["patterns"][pair["pattern"]] = \
                stats["patterns"].get(pair["pattern"], 0) + 1
            if keep and len(pairs) >= keep:
                return pairs, stats
    return pairs, stats


def write_pairs(path, pairs):
    """Write JSONL under a refused-if-in-repo path; returns the path."""
    assert_local(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    return path


def load_pairs(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def audit_sample(pairs, every=10, seed="reader-audit"):
    """A deterministic 1-in-`every` sample, by hashed pair id.

    Deterministic because a "random" sample that changes each run cannot be
    quoted as a precision estimate: the next run would sample different pairs
    and the number would move without any model changing.
    """
    out = []
    for pair in pairs:
        key = "%s\0%s\0%s" % (seed, pair.get("question", ""), pair.get("answer", ""))
        if int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % every == 0:
            out.append(pair)
    return out


def audit_checks(pairs):
    """Automatic precision checks over an audit sample; counts only."""
    checks = {"n": len(pairs), "answer_in_context": 0, "question_has_alpha": 0,
              "answer_has_alpha": 0, "unique_questions": 0}
    seen = set()
    for pair in pairs:
        answer = S.normalise(pair.get("answer", ""))
        checks["answer_in_context"] += 1 if pair.get("answer_in_context") else 0
        checks["question_has_alpha"] += 1 if _ALPHA.search(pair.get("question", "")) else 0
        checks["answer_has_alpha"] += 1 if _ALPHA.search(answer) else 0
        if pair.get("question") not in seen:
            seen.add(pair.get("question"))
            checks["unique_questions"] += 1
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(local_root(), "mined", "pairs.jsonl"))
    ap.add_argument("--audit-out", default="")
    ap.add_argument("--lme", default=os.environ.get(
        "REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json"))
    ap.add_argument("--limit", type=int, default=0, help="sections to read")
    ap.add_argument("--keep", type=int, default=0, help="stop after this many pairs")
    ap.add_argument("--roundtrip-k", type=int, default=ROUNDTRIP_K)
    ap.add_argument("--audit-every", type=int, default=10)
    ap.add_argument("--stats-out", default="")
    args = ap.parse_args(argv)

    root = os.path.dirname(HERE)
    if root not in sys.path:
        sys.path.insert(0, root)
    from organ.consumer.rust_organ import RustOrgan
    organ = RustOrgan.from_env()
    if organ is None:
        print("no rebar-organ binary; set REBAR_ORGAN_RS_BIN", file=sys.stderr)
        return 3
    leak = S.LeakIndex.from_lme(args.lme)
    try:
        pairs, stats = mine(organ, leak, limit=args.limit or None,
                            roundtrip_k=args.roundtrip_k, keep=args.keep)
    finally:
        organ.close()
    write_pairs(args.out, pairs)
    sample = audit_sample(pairs, every=args.audit_every)
    stats["audit"] = audit_checks(sample)
    stats["out"] = args.out
    stats["lme"] = leak.to_json()
    if args.audit_out:
        write_pairs(args.audit_out, sample)
        stats["audit_out"] = args.audit_out
    if args.stats_out:
        with open(args.stats_out, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2, sort_keys=True)
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
