#!/usr/bin/env python3
"""What the pointer reads, on the rows where every trained checkpoint read nothing.

This measures the path item 19 asked for, not a model: the template is taken from the
gold target so the value is the only thing under test, and the value has to come out of
the document through `tool_system/spanselect.py`. That is the honest upper bound of the
pointer - a wrong template would lose rows this instrument never charges for - and it is
the number that matters, because the same 400 rows through five checkpoints and two
training levers produced 0 of 177 on the column where a constant template cannot answer.

The comparison is like for like by construction: the unguessable set is computed with the
harness's own prior (`eval_window.prior_best`), so "0 of 177" and this figure count the
same rows. Visibility is not a filter here, because a pointer reaches any offset in the
page; restricting to the 512-byte window would be measuring the model's reach and not the
path's.

Scores come from the checkpoint, which is what makes this a pointer rather than a regex:
the candidate's own bytes are scored where the slot sits, and the literal the template
puts after the slot is scored by feeding the candidate back through the model. Both come
from `copy_ceiling`, so there is one implementation of each and this script adds only the
composition.

The layout is the trainer's, not this script's: `[EOT] doc \\n question \\ntool> target`,
with the document budget coming from `train_intent.long_budget` itself. The first version
of this instrument left the question out and showed the page's tail, which is two
departures from the data the checkpoint was trained on - and it is why a numeric slot
could not be adjudicated: the model was asked to choose between `404` and `412` while
shown a part of the page the answer was never in.

`--local` is item 19's next action: score each candidate inside the passage it came from
rather than at the slot with the page's tail behind it. A cheap first pass over the whole
page picks a shortlist, and the passage around each shortlisted occurrence does the
adjudicating, which is a retrieval step and the only thing that can separate two numbers
the template surrounds identically.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import torch

import eval_window as W
import train_intent as T
from copy_ceiling import boundary_scores, own_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "tool_system"))
import pointer as P                        # noqa: E402  (wants the path above)
import spanselect as S                     # noqa: E402

EOT = 256
TOOL_PREFIX = T.TOOL_PREFIX
RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"


def prior_over(rows):
    """Per family, what always answering its commonest target would score.

    The same computation the window harness uses, over the same rows, so the reading
    column here and the 0 of 177 there are the same set rather than two sets that
    resemble each other.
    """
    best = {}
    for family in {r.get("family", "?") for r in rows}:
        wants = [W.normalise(str(r.get("target", "")))
                 for r in rows if r.get("family", "?") == family]
        best[family] = max(Counter(wants).values()) / max(1, len(wants))
    return best


def band(n, total):
    if not total:
        return [0.0, 0.0]
    p = n / float(total)
    half = 1.96 * (p * (1.0 - p) / total) ** 0.5
    return [round(100 * max(0.0, p - half), 1), round(100 * min(1.0, p + half), 1)]


# The literals that tell a grammar its slot holds a number rather than a token. These
# are read off the template and never off the answer: a slot followed by ` days` or
# ` dollars` is a measure, and a slot followed by ` to my shopping list` is a thing.
# Declaring a kind is also the only way to stop the two failures the pointer actually
# had - a span that ran across the template boundary, and a span that began inside a
# word - because neither is a scoring failure and no better score removes it.
MEASURES = (b" dollars", b" cents", b" days", b" weeks", b" months", b" years",
            b" minutes", b" hours", b" times", b" percent")

def declare_for(prefix, suffix, room):
    """The slot a grammar would declare for a value between `prefix` and `suffix`.

    A measure gets digits and a short width, anything else gets whole tokens and a roomy
    one, and the role comes from the template's own words rather than from the kind -
    `pointer.role_for`, because which half of the page an answer lives in is the product's
    decision and not this harness's.
    Returns None when the tail cannot hold even one byte, so the caller can say the value
    is unanswerable rather than silently choosing a shorter one.
    """
    if room < 1:
        return None
    role = P.role_for(prefix)
    if suffix and suffix.startswith(MEASURES):
        return S.declare(1, min(6, room), "digits", role)
    return S.declare(1, min(24, room), "word", role)


def served():
    """The decoder the product ships, for the rows that carry nothing to copy.

    A routed system answers a `control` or `none` row from the decoder and a
    value-bearing row from the pointer, and the two are different halves of one product
    rather than two competitors. Enabled here because this script exists to read that
    half too; the checkpoint is the one the unit runs.
    """
    os.environ.setdefault("REBAR_DECODER", "1")
    os.environ.setdefault("REBAR_INTENT_CKPT",
                          "/data/ornith-byte/rebar8_intent_v3d.pt")
    import intent_decoder
    return intent_decoder


STOP = frozenset(b"""a an and are as at be been but by did do does for from had has have
how i if in into is it its me my not of on or our so than that the their them then there
these this those to was we were what when where which who why will with you your""".split())


def content_words(*texts, min_len=4):
    """The words in a question and a template that could index a page.

    A question names what it is about - `the ticket`, `the notice period` - and a page
    repeats those names next to the value. They are used here as an index and never as a
    decision: a candidate near one of them is worth a passage forward and one near none of
    them is not, which is the difference between reranking eight spans that exclude the
    answer and reranking the ones the question actually points at.

    The length floor is four because three letters is mostly grammar, with one exception
    that matters: a time is written `6pm` or `9am` and that is the whole anchor for a
    meeting. Callers that index a record pass three rather than widening this for everyone.
    """
    words = set()
    for text in texts:
        for word in text.lower().split():
            word = word.strip(b".,;:!?\"'()[]-")
            if len(word) >= min_len and word not in STOP:
                words.add(word)
    return words


def anchored(doc, span, words, reach=64):
    """Whether a candidate has one of those names near it, so it is worth scoring.

    No claim that the nearest one is right: this only decides what is cheap enough to
    put in front of the model, because scoring every span of a 2.5 KB page inside its own
    passage is a forward per candidate and the page has thousands.
    """
    at = doc.find(span)
    if at < 0 or not words:
        return True
    around = doc[max(0, at - reach):at + len(span) + reach].lower()
    return any(word in around for word in words)


def follows(doc, span, head):
    """Whether the page puts the template's next word right after this candidate.

    The sharpest index available without a model: a command says `i spent ___ dollars on
    ticket`, so a number the page follows with `dollars` is a candidate and a number it
    follows with `months` is not. The template's own next token is free, exact, and it is
    the one piece of the command that constrains the page rather than describing it.
    """
    at = doc.find(span)
    if at < 0:
        return False
    if not head:
        return True
    after = doc[at + len(span):at + len(span) + len(head) + 3]
    return after.lstrip()[:len(head)].lower() == head.lower()


def index_words(doc, words, max_count=8):
    """The names in a question, as this page uses them: the rare words that appear.

    A question and a command share a handful of words with the page - `ticket`, `notice
    period`, `omeprazole` - and the rest of what they say (`spent`, `dollars`, `amount`)
    is vocabulary the page uses everywhere. Frequency in this page is the whole test, so
    `ticket` beats `dollars` because the page says `dollars` forty times and `ticket` once.
    A word the page uses more than `max_count` times is not a name at all: using it as an
    index selects the page rather than a line, which is what the first version of this did
    and why it never narrowed to fewer than forty lines.
    """
    seen = []
    for word in words:
        count = doc.lower().count(word)
        if 0 < count <= max_count:
            seen.append((count, word))
    seen.sort()
    return [word for _, word in seen[:3]]


def index_candidates(doc, slot, words, max_lines):
    """Candidates taken only from the lines the question's names point at.

    A receipt answers its own question on one line - `ticket    404` - and a medication
    card answers its own on one line - `omeprazole  20mg at 11am`. The line is an index
    rather than a passage to be read: it either holds the name or it does not, which is a
    byte test, and the value is then the span of the declared kind on that line. Nothing
    here asks a model which number is meant, because the previous two rounds measured that
    no model in this repository can answer that question at any reach yet trained.
    """
    lines = [line for line in doc.split(b"\n")
             if any(word in line.lower() for word in words)]
    spans = set()
    for line in lines[:max_lines]:
        spans.update(S.candidates(line, slot))
    return lines, spans


def index_lines(doc, words):
    """The lines the question's names point at, each with the offset it starts at.

    The offset is what makes a record readable: a line says `I am free saturday at 6pm`
    and the person who wrote it is the field above, so the answer needs the position of the
    match and not only its text.
    """
    found, pos = [], 0
    for line in doc.split(b"\n"):
        if any(word in line.lower() for word in words):
            found.append((pos, line))
        pos += len(line) + 1
    return found


def prompt_for(shown, question):
    """The trainer's layout, built in one place so it can be checked against it.

    `[EOT] doc \\n question \\ntool> target`. It lives in a function because the first
    version of this instrument built the same thing inline without the question, and a
    layout fault of that kind does not raise - it just reads as a smaller number, which
    is the worst kind of bug to have in a measuring device.
    """
    return ([EOT] + list(shown) + [10] + list(question.encode("utf-8"))
            + list(TOOL_PREFIX))


def layout_problem():
    """Why this script's prompt is not the trainer's layout, or None if it is.

    Two claims, both checked rather than believed: that the trainer puts the question and
    the prefix immediately before the target, and that this script puts the question and
    the prefix at the end of what it builds. It runs at startup against
    `train_intent.long_example` itself, so the day the trainer changes its layout this
    device says so instead of quietly measuring a different task.
    """
    import random
    row = {"text": "a page of ordinary words " * 40, "question": "what is the total",
           "target": "spent 12 dollars", "answer_at": 400}
    made = T.long_example(row, 2048, random.Random(0), window=2048)
    if made is None:
        return "the trainer would not build the example this check needs"
    ids, _ = made
    question = row["question"].encode("utf-8")
    needle = question + T.TOOL_PREFIX + row["target"].encode("utf-8")
    blob = bytes([b for b in ids if b != EOT])
    if needle not in blob:
        return ("the trainer no longer puts question + prefix + target together, so "
                "this script's layout is not the layout it was written against")
    ours = prompt_for(b"a page", row["question"])
    tail = list(question) + list(T.TOOL_PREFIX)
    if ours[-len(tail):] != tail:
        return "this script does not end its prompt with the question and the prefix"
    if ours[-len(tail) - 1] != 10:
        return ("this script does not separate the document from the question with a "
                "newline, which the trainer's layout does")
    return None


def passage_around(doc, span, room):
    """The window of page a candidate sits inside, sliced the way training slices it.

    `train_intent.long_slice` puts the answer at a depth inside a window of `room`
    bytes so a reader learns to reach rather than to look at the tail. The same shape
    here, centred on the occurrence: a candidate scored against the bytes that actually
    surround it is a different question from the same candidate scored against the end of
    the page, and only the first one can tell `404` from `412` when the template surrounds
    both with ` dollars`.
    """
    at = doc.find(span)
    if at < 0 or room < 1:
        return b""
    deep = min(len(doc), room)
    lo = at - (deep - len(span)) // 2
    lo = max(0, min(lo, len(doc) - deep))
    return doc[lo:lo + deep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--carry", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lo", type=int, default=1,
                    help="the width a slot declares, low end")
    ap.add_argument("--hi", type=int, default=12,
                    help="the width a slot declares, high end")
    ap.add_argument("--declare", action="store_true",
                    help="declare each slot's kind and width from the template's own "
                         "literal instead of one width for the whole page")
    ap.add_argument("--route", action="store_true",
                    help="answer rows that carry no value with the shipped decoder "
                         "rather than refusing them, as a routed product would")
    ap.add_argument("--local", action="store_true",
                    help="score each candidate inside the passage it came from rather "
                         "than at the slot with the page's tail behind it")
    ap.add_argument("--local-pool", type=int, default=8, dest="local_pool",
                    help="how many candidates the cheap whole-page pass keeps for the "
                         "passage scoring, because a forward per candidate is the cost")
    ap.add_argument("--anchor", action="store_true",
                    help="shortlist only candidates with a content word from the "
                         "question or the template near them, since the question names "
                         "what the page is about and the page repeats that name")
    ap.add_argument("--record", action="store_true",
                    help="read the value as a field of the message whose body the "
                         "question points at, for a record that states its fields above "
                         "the sentence that names the time. Measured on the 56 meeting "
                         "rows: the value is on a field line in all 56 and the day and "
                         "time are in a different block in all 56")
    ap.add_argument("--record-blocks", type=int, default=4, dest="record_blocks",
                    help="how many blocks above the matched line to read fields from")
    ap.add_argument("--index", action="store_true",
                    help="take candidates from the lines the question's own names point "
                         "at, rather than from every span in the page")
    ap.add_argument("--index-lines", type=int, default=40, dest="index_lines")
    ap.add_argument("--index-all", action="store_true",
                    help="restrict every row to its indexed lines, which is the honest "
                         "reading of the mechanism and measurably the wrong product")
    ap.add_argument("--family", default="",
                    help="score only this family, so a bar can be measured without "
                         "paying for the rest of the rows")
    ap.add_argument("--no-boundary", dest="boundary", action="store_false",
                    help="score candidates by their own bytes only")
    ap.add_argument("--boundary-tail", type=int, default=3, dest="boundary_tail")
    ap.add_argument("--boundary-top", type=int, default=64, dest="boundary_top")
    ap.add_argument("--doc-budget", type=int, default=512, dest="doc_budget",
                    help="bytes of the page shown to the model. The selector "
                         "still searches the whole page: the model's reach is one "
                         "window by measurement, so showing it more cannot change "
                         "a score and costs the memory the cost probe recorded "
                         "(5.28 GB for a 32 KB page at batch 1)")
    ap.add_argument("--tag", default="readpath")
    ap.add_argument("--out", default=None)
    ap.add_argument("--runlog", default=RUNLOG)
    a = ap.parse_args()

    problem = layout_problem()
    if problem:
        sys.stderr.write("read_path: %s\n" % problem)
        return 2

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    carry = a.carry or a.window
    model, ck, kw, pidx = T.load_model(a.ckpt, dev)
    model.window = a.window
    model.carry = carry
    model.win_kv = carry
    for blk in getattr(model, "blocks", []):
        blk.window = a.window
    model.eval()

    # The prior is computed over every row in the file and not over the ones a limit
    # leaves: a family's commonest target is a property of the corpus, and measuring it
    # on twenty rows would call every family guessable and empty the reading column.
    everything = [json.loads(line) for line in open(a.val, encoding="utf-8")]
    best = prior_over(everything)
    rows = everything[:a.limit] if a.limit else everything
    if a.family:
        rows = [row for row in rows if row.get("family") == a.family]
    D = served() if a.route else None

    results, times = [], []
    for index, row in enumerate(rows):
        got, want = None, str(row.get("target", "")).encode()
        family = row.get("family", "?")
        doc = str(row.get("text", "")).encode()
        values = row.get("values") or []
        entry = {"family": family, "doc_bytes": len(doc),
                 "unguessable": (row.get("answer_at") is not None
                                 and best.get(family, 0.0) < 0.05)}
        if not values:
            if D is not None:
                said = D.decode(str(row.get("question", "")))
                entry.update(
                    exact=bool(said) and (W.normalise(said)
                                          == W.normalise(str(row.get("target", "")))),
                    refused=None if said else "the decoder answered nothing",
                    routed="decoder", command=said or None)
            else:
                entry.update(exact=False, refused="no value in the row")
            results.append(entry)
            continue
        value = str(values[0]).encode()
        at = want.find(value)
        if at < 0 or not value:
            entry.update(exact=False, refused="the value is not in the target")
            results.append(entry)
            continue
        prefix, suffix = want[:at], want[at + len(value):]
        room = len(want) - at
        if a.declare:
            slot = declare_for(prefix, suffix, room)
            if slot is None:
                entry.update(exact=False,
                             refused="the value is longer than the tail")
                results.append(entry)
                continue
        else:
            hi = min(a.hi, room)
            if hi < a.lo:
                entry.update(exact=False,
                             refused="the value is longer than the tail")
                results.append(entry)
                continue
            slot = S.declare(a.lo, hi)
        entry["expressible"] = slot.hi >= max(slot.lo, len(value))
        entry["kind"] = slot.kind
        entry["role"] = slot.role

        # The page the model is shown and the page the selector searches are different
        # things on purpose. The model attends one window, so bytes beyond it cannot
        # change a score - that is measured, not assumed, and it is why a 32 KB page
        # costs 5.28 GB for nothing. The selector still proposes from the whole page,
        # because reaching beyond the model's window is the entire job.
        #
        # The budget is the trainer's own: `long_budget` subtracts the question, the
        # prefix and the target from the window, because a document longer than what is
        # left puts the answer-bearing line further back than the model can attend. Using
        # anything else here would measure a layout the checkpoint was never trained on.
        question = str(row.get("question", ""))
        room = T.long_budget(10 ** 9, question, str(row.get("target", "")),
                             a.window)
        shown = doc[-room:] if room > 0 else b""
        prompt = prompt_for(shown, question)
        ids = torch.tensor([prompt + list(want[:-1])], device=dev,
                           dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        head = logits[0, len(prompt) - 1:len(prompt) - 1 + len(want)]
        log_probs = torch.log_softmax(head.float(), dim=-1)

        def own(span, _lp=log_probs, _at=at):
            return float(own_score(_lp, _at, span, True))

        pool, bfun, pick = None, None, own
        if a.record and slot.role == "person":
            # Item 19 (e) and (f): a slot whose template declares a person. The day and
            # the time are in a body line, the person is in the header above it, and the
            # read is the step between the two rather than a search of the page. The gate
            # is the declared role and not the kind: a `word` slot is a person in
            # `schedule a meeting with X` and an item in `add X to my shopping list`, so
            # keying this off the kind applied it to `shopping` and lost that family
            # (70 of 70 to 12 of 70, plan section 2.20). Three letters is the floor on
            # the words here because a time is written `6pm` and that is the anchor this
            # family turns on.
            words = index_words(doc, content_words(question.encode("utf-8"),
                                                   prefix, suffix, min_len=3))
            hits = index_lines(doc, words)
            entry["record_words"] = len(words)
            entry["record_hits"] = len(hits)
            if hits:
                # The line carrying the most of the question's own names is the sentence
                # the record is about; the person is a field above it.
                anchor_line = max(hits, key=lambda pair: sum(
                    1 for word in words if word in pair[1].lower()))
                spans, fields = P.record_spans(doc, anchor_line[0], slot,
                                               a.record_blocks)
                entry["record_fields"] = fields
                entry["gold_in_record"] = value in spans
                if spans:
                    pool = sorted(spans, key=lambda c: -own(c))[:a.boundary_top]
        if pool is None and a.index:
            # Item 19 (d): the page is indexed by the question's own names, so the
            # shortlist is the lines the question points at rather than the spans the
            # model happens to like. The two previous rounds measured that ranking by a
            # model's likelihood loses the answer before any rerank can find it, and a
            # line that holds the name is a byte test rather than a judgement.
            words = index_words(doc, content_words(question.encode("utf-8"),
                                                   prefix, suffix))
            lines, spans = index_candidates(doc, slot, words, a.index_lines)
            entry["index_words"] = len(words)
            entry["index_lines"] = len(lines)
            entry["index_cands"] = len(spans)
            entry["gold_in_index"] = value in spans
            if spans:
                pool = sorted(spans, key=lambda c: -own(c))[:a.boundary_top]
                entry["index_singleton"] = len(pool) == 1
                # The index is a determiner, not a restrictor. When the lines it found
                # hold exactly one span of the declared kind the answer needs no
                # judgement, and the run that restricted every row to its indexed lines
                # lost the name slots outright (meds 63 of 63 became 0) because a line of
                # prose holds hundreds of whole tokens where a receipt line holds one
                # number. So it answers only where it is unambiguous and leaves the rest
                # to the path that was already reading them.
                # The index is a determiner where a line is fragile and a restrictor where
                # it is not, and which of those it is follows from the declaration rather
                # than from a preference. A receipt answers its question on one line that
                # holds one number there, so restricting to it is safe and profitable
                # (expense 41.4% to 67.2%). A line of prose holds hundreds of whole tokens
                # for a word slot, so restricting to it throws the answer away (meds 100%
                # to 0), and the same measurement says the unique case is still exact.
                if a.index_all or (slot.kind != "digits" and len(pool) != 1):
                    pool = None
                    entry.pop("index_singleton", None)
        if pool is None and (a.boundary or a.local):
            # One shortlist, sized by whichever stage will spend a forward on it: the
            # whole-page own score is cheap enough to rank thousands, a passage forward
            # per candidate is not, so a local rerank keeps eight.
            top = a.local_pool if a.local else a.boundary_top
            if a.anchor:
                words = content_words(question.encode("utf-8"), prefix, suffix)
                head = (suffix.split()[0].strip(b".,;:!?\"'()[]-").lower()
                        if suffix.split() else b"")
                cands = [c for c in S.candidates(doc, slot)
                         if follows(doc, c, head) and anchored(doc, c, words)]
                if not cands:
                    cands = [c for c in S.candidates(doc, slot)
                             if anchored(doc, c, words)]
                entry["anchored"] = len(cands)
            else:
                cands = S.candidates(doc, slot)
            pool = sorted(cands, key=lambda c: -own(c))[:top]
        if a.boundary and pool:
            literal = list(suffix[:a.boundary_tail]) or [10]
            scored = boundary_scores(model, torch, pidx, dev, prompt, want, at,
                                     pool, literal)
            bfun = lambda span, _s=scored: _s.get(span, float("-inf"))  # noqa: E731
        if a.local and pool:
            # Item 19 (c): the same candidate, scored inside the bytes that surround its
            # own occurrence instead of at the slot with the page's tail behind it.
            deep = min(len(doc), room) if room > 0 else 0
            local = {}
            for span in pool:
                head = prompt_for(passage_around(doc, span, deep), question)
                ids_l = torch.tensor([head + list(span)], device=dev,
                                     dtype=torch.long)
                with torch.no_grad():
                    lg, _ = model(ids_l, ids_cpu=ids_l.cpu(), persistent_index=pidx)
                cut = len(head)
                lp = torch.log_softmax(
                    lg[0, cut - 1:cut - 1 + len(span)].float(), dim=-1)
                local[span] = float(own_score(lp, 0, span, True))
            pick = lambda span, _l=local, _o=own: _l.get(span, _o(span))  # noqa: E731
            entry["gold_in_pool"] = value in local
        rd = P.read(doc, prefix, suffix, slot, own=pick, boundary=bfun,
                    spans=pool)
        got = rd.command
        times.append(time.time() - t0)
        entry.update(exact=(got is not None and got.strip() == want.strip()),
                     refused=rd.refused, value=rd.value.decode("utf-8", "replace")
                     if rd.value else None,
                     evidence=rd.evidence, signals=rd.signals,
                     command=got.decode("utf-8", "replace") if got else None,
                     want=row.get("target"))
        results.append(entry)
        if (index + 1) % 50 == 0:
            print("  %d/%d" % (index + 1, len(rows)), flush=True)

    def bucket(name, group):
        n = len(group)
        hits = sum(1 for r in group if r["exact"])
        print("  %-22s n=%-4d exact %5.1f%%" % (name, n, 100.0 * hits / max(1, n)))
        return n, hits

    print()
    n, hits = bucket("all rows", results)
    with_value = [r for r in results if r.get("kind")]
    value_n, value_hits = bucket("rows with a value", with_value)
    routed = [r for r in results if r.get("routed")]
    if routed:
        bucket("rows routed to the decoder", routed)
    hard = [r for r in results if r["unguessable"]]
    hard_n, hard_hits = bucket("a guess cannot answer", hard)
    refused = sum(1 for r in results if r["refused"])
    print("  refused by the path     %5.1f%%  (%d)"
          % (100.0 * refused / max(1, n), refused))
    indexed = [r for r in results if r.get("index_cands")]
    if a.index:
        # The two stages of (d), counted apart: how often the names narrow the page to a
        # shortlist that holds the value, and how often the shortlist is a single span
        # that therefore needs no decision at all. A figure that mixed them would hide
        # exactly the failure the anchored run paid for.
        held = [r for r in indexed if r.get("gold_in_index")]
        print("  index held the value    %5.1f%%  (%d of %d)"
              % (100.0 * len(held) / max(1, len(indexed)), len(held), len(indexed)))
        singles = [r for r in indexed if r.get("index_singleton")]
        print("  index narrowed to one   %5.1f%%  (%d of %d), of those right %5.1f%%"
              % (100.0 * len(singles) / max(1, len(indexed)), len(singles),
                 len(indexed),
                 100.0 * sum(1 for r in singles if r["exact"]) / max(1, len(singles))))
    print()
    if a.record:
        # The two stages of (e) counted apart, for the same reason the index stages are:
        # a record read that finds the wrong message and a record read that finds the
        # right one and ranks its fields badly are different faults with different fixes.
        recs = [r for r in results if r.get("record_hits")]
        heldr = [r for r in recs if r.get("gold_in_record")]
        print("  record found a message  %5.1f%%  (%d of %d)"
              % (100.0 * len(recs) / max(1, n), len(recs), n))
        if recs:
            print("  its fields held the value %5.1f%%  (%d of %d)"
                  % (100.0 * len(heldr) / len(recs), len(heldr), len(recs)))
    for family in sorted({r["family"] for r in results}):
        bucket(family, [r for r in results if r["family"] == family])

    summary = {
        "ckpt": a.ckpt, "window": a.window, "rows": n,
        "exact_pct": round(100.0 * hits / max(1, n), 1),
        "exact_ci_pct": band(hits, n),
        "unguessable_n": hard_n,
        "unguessable_exact_n": hard_hits,
        "unguessable_exact_pct": round(100.0 * hard_hits / max(1, hard_n), 1),
        "unguessable_ci_pct": band(hard_hits, hard_n),
        "refused_n": refused,
        "declare": bool(a.declare), "route": bool(a.route),
        "index": bool(a.index), "index_lines": a.index_lines,
        "record": bool(a.record), "record_blocks": a.record_blocks,
        "record_found_n": sum(1 for r in results if r.get("record_hits")),
        "gold_in_record_n": sum(1 for r in results if r.get("gold_in_record")),
        "local": bool(a.local), "local_pool": a.local_pool,
        "gold_in_pool_n": sum(1 for r in with_value if r.get("gold_in_pool")),
        "pointer_n": value_n, "pointer_exact_n": value_hits,
        "routed_n": len(routed),
        "kinds": sorted({r.get("kind") for r in with_value if r.get("kind")}),
        "lo": a.lo, "hi": a.hi, "boundary": bool(a.boundary),
        "boundary_tail": a.boundary_tail, "boundary_top": a.boundary_top,
        "doc_budget": a.doc_budget,
        "p50_ms": round(1000 * sorted(times)[len(times) // 2], 1) if times else None,
        "tag": a.tag,
    }
    print()
    print("pointer: exact %.1f%% (%d/%d, CI %s), reading column %.1f%% (%d/%d, CI %s)"
          % (summary["exact_pct"], hits, n, summary["exact_ci_pct"],
             summary["unguessable_exact_pct"], hard_hits, hard_n,
             summary["unguessable_ci_pct"]))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as handle:
            json.dump(dict(summary, results=results), handle, indent=1)
        print("wrote %s" % a.out)
    if a.runlog:
        with open(a.runlog, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(summary, path="pointer", kind="eval",
                                         at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
                         + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
