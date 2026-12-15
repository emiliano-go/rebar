"""Does the model fail to read, or fail to prefer what it read?

Every stage of the ladder scores 0 where a guess cannot answer, and a 0 does not
say whether the answer was absent from the model's distribution or present and
outranked by a prior over the vocabulary it was trained to emit. Those two call
for opposite work. An absent span needs a mechanism - a pointer, retrieval, an
organ that carries the span rather than regenerating it. A span that is merely
outranked needs the objective or the decoding to stop rewarding the prior, which
is what S2d's value-only loss is for.

So this does not decode. It runs each target through the model with the true
prefix in front of it - one forward per row, the arithmetic `through_target`
already uses for short pairs - and records where the gold byte ranked among the
260 outputs at each position, restricted to the bytes the row says had to be
read (`values`). The template bytes around them are scored the same way, because
the contrast is the measurement: a checkpoint that puts "i spent " first and the
amount at rank 400 is not reading, and one that puts the amount first is reading
and losing the tie.

Reading the output:

  * gold first for most value bytes means the served decode loses by tie-breaking
    or by the channel, and the ladder's zero is a decoding artefact.
  * gold inside the top 20 but rarely first means the information is there and
    the prior wins, so the prior is what has to move.
  * gold absent from the top 100 means the span is not represented at all, and no
    reweighting of the same loss will find it.
"""
import argparse
import json
import os
import sys

import torch

import eval_window as W
import train_intent as T
import ledger

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "tool_system"))
import spanselect                       # noqa: E402  (wants the path above)


EOT = T.EOT
TOOL_PREFIX = T.TOOL_PREFIX
RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"


def spans_of(want, value):
    """Every (start, end) where the value's bytes sit inside the target."""
    needle = bytes(str(value), "utf-8")
    if not needle:
        return []
    out, at = [], want.find(needle)
    while at >= 0:
        out.append((at, at + len(needle)))
        at = want.find(needle, at + 1)
    return out


def scored_positions(want, values):
    """The target positions whose byte had to be read out of the document."""
    keep = set()
    for value in values:
        for start, end in spans_of(want, value):
            keep.update(range(start, end))
    return sorted(keep)


def ranks_at(logits, want, positions):
    """Rank of the gold byte at each position, 1 being the model's own first."""
    if not positions:
        return []
    idx = torch.tensor(positions, device=logits.device, dtype=torch.long)
    gold = torch.tensor([want[i] for i in positions], device=logits.device,
                        dtype=torch.long)
    rows = logits.index_select(0, idx)
    picked = rows.gather(1, gold.view(-1, 1))
    # strictly greater counts, plus one for the tie the gold byte itself holds:
    # a byte the model likes best scores 1 whatever else shares its value
    return (rows > picked).sum(1).add(1).tolist()


def rank_buckets(ranks):
    """How many of these bytes the model had in reach at each cut."""
    if not ranks:
        return None
    n = float(len(ranks))
    return {
        "n": len(ranks),
        "top1_pct": 100.0 * sum(1 for r in ranks if r <= 1) / n,
        "top5_pct": 100.0 * sum(1 for r in ranks if r <= 5) / n,
        "top20_pct": 100.0 * sum(1 for r in ranks if r <= 20) / n,
        "top100_pct": 100.0 * sum(1 for r in ranks if r <= 100) / n,
        "median": sorted(ranks)[len(ranks) // 2],
        "worst": max(ranks),
    }


def value_spans(want, values):
    """Each value's own span in the target, so a walk can be compared to it."""
    out = []
    for value in values:
        for start, end in spans_of(want, value):
            out.append((start, end, bytes(str(value), "utf-8")))
    return out


def walk(head, start, length, evidence):
    """The likeliest bytes that keep the value a string the document holds.

    Each candidate is tested by its *prefix*, not by the byte alone: a value
    assembled this way is a substring of the document by construction, which is
    the point. A byte the evidence does not carry cannot be emitted, and the walk
    stops rather than inventing the rest, so a value that cannot be grounded comes
    back short and reads as a refusal rather than as a plausible number.
    """
    out, prefix = b"", b""
    for i in range(length):
        order = torch.argsort(head[start + i], descending=True).tolist()
        chosen = None
        for byte in order:
            if byte > 255:
                continue
            trial = prefix + bytes([byte])
            if evidence.find(trial) >= 0:
                chosen = byte
                break
        if chosen is None:
            break
        out += bytes([chosen])
        prefix = out
    return out


def plain_walk(head, start, length):
    """The same bytes with no evidence rule: whatever the model likes best."""
    picked = [b for b in head[start:start + length].argmax(-1).tolist() if b <= 255]
    return bytes(picked)


def candidate_spans(doc, length):
    """Every distinct substring of the document of the given length."""
    return {doc[at:at + length] for at in range(len(doc) - length + 1)}


def candidate_spans_search(doc, lo, hi, room):
    """Every distinct substring whose length is in the range and fits the room.

    A selector does not know how long a value is - the template only says where the
    slot begins - so it has to offer lengths and let the score decide. A candidate
    that runs past the slot therefore has to predict the literal that follows it,
    which is a real penalty and not an unfair one: a value chosen too long is a
    wrong command. `room` is how many positions the answer still has.
    """
    out = set()
    for length in range(lo, min(hi, room) + 1):
        out |= candidate_spans(doc, length)
    return out


def rank_spans(log_probs, at, gold, candidates, room=None, mean=False):
    """Where a value sits among the document's own substrings, scored as spans.

    A span is scored by every one of its bytes at once, which is the difference
    from the byte-wise walk: a single document byte is shared by many words, while
    a whole word is not. A pointer decoder that picks the best span needs the value
    to come first; this says how often it does, and how much a later candidate
    (top 3) would buy. Returns the rank (1 is best) and how many were considered.

    `room` bounds how many positions the answer has left, so a candidate longer than
    the slot cannot borrow the literal's bytes and score itself against them. `mean`
    divides by the candidate's length, which a search over lengths needs: a raw sum
    of log-probabilities is always smaller for a longer candidate, so summing would
    answer "one byte" to every question.
    """
    if room is None:
        room = len(log_probs) - at

    def score(candidate):
        if len(candidate) > room:
            return float("-inf")
        total = sum(float(log_probs[at + i][byte])
                    for i, byte in enumerate(candidate))
        return total / len(candidate) if mean else total

    best = score(gold)
    above = sum(1 for cand in candidates if score(cand) > best)
    return above + 1, len(candidates)


def own_score(log_probs, at, span, mean=True):
    """A span scored by its own bytes, the way rank_spans scores one."""
    total = sum(float(log_probs[at + i][byte]) for i, byte in enumerate(span))
    return total / len(span) if mean else total


def boundary_scores(model, torch, pidx, dev, prompt, want, at, cands, literal,
                    batch=48):
    """What the literal after the slot costs, for each candidate in turn.

    A candidate has to be fed to the model to be judged by what follows it, because
    that is the only thing that separates a value from a prefix of itself: "6" and
    "60" are both plausible as bytes, and only the byte after them says which one the
    template was waiting for. `literal` is the template's own next text, which a
    grammar knows without knowing how long a value is, so nothing here needs the
    answer's length to find the literal - only to measure with it afterwards.

    Each sequence is the same prompt and target prefix with one candidate spliced in,
    so the batches share everything except the bytes under test.
    """
    scores = {}
    order = sorted(cands)
    for start in range(0, len(order), batch):
        chunk = order[start:start + batch]
        seqs = [prompt + list(want[:at]) + list(cand) + list(literal)
                for cand in chunk]
        widest = max(len(seq) for seq in seqs)
        ids = torch.tensor([seq + [EOT] * (widest - len(seq)) for seq in seqs],
                           device=dev, dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        logp = torch.log_softmax(logits.float(), dim=-1)
        for row, cand in enumerate(chunk):
            # logits at p predict the byte at p + 1, so the first literal byte, which
            # sits at len(prompt) + at + len(cand), is read one position earlier
            base = len(prompt) + at + len(cand) - 1
            total = 0.0
            for j, byte in enumerate(literal):
                total += float(logp[row, base + j, byte])
            scores[cand] = total / float(len(literal) or 1)
    return scores


def width_admits(gold, lo, hi):
    """Whether a declared width could ever choose this value.

    A selector cannot return a span longer than its declared width, so a gold outside
    it is unanswerable rather than chosen badly. Ranking one anyway scored a long gold
    against short candidates and inflated the width curve; this keeps "a width that
    cannot express the value" apart from "a width that chose wrongly", which are the
    two different things a narrower width buys and costs.
    """
    return lo <= len(gold) <= hi


def spanselect_pick(log_probs, at, doc, lo, hi, mean):
    """The shipping selector's answer, ranked by the same forward pass.

    rank_spans answers "where does the gold sit among the candidates". This asks
    tool_system/spanselect.py what it would actually choose, so the product module and
    the research measurement can be compared on identical rows: they must agree, and a
    disagreement is a bug in one of them rather than a fact about the model.
    """
    slot = spanselect.declare(lo, hi)

    def score(span):
        total = sum(float(log_probs[at + i][byte]) for i, byte in enumerate(span))
        return total / float(len(span)) if mean else total

    best, _, considered = spanselect.rank(doc, slot, score)
    return best, considered


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", default="/data/ornith-byte/longctx/v3-read400/val.jsonl")
    ap.add_argument("--window", type=int, default=512,
                    help="the window the checkpoint is scored at; the answer is "
                         "placed inside it, so a miss is not a placement problem")
    ap.add_argument("--carry", type=int, default=0)
    ap.add_argument("--depth", type=float, default=0.5,
                    help="where inside the window the answer-bearing line sits")
    ap.add_argument("--limit", type=int, default=160)
    ap.add_argument("--greedy", action="store_true",
                    help="also decode each row from nothing but the document, so "
                         "the per-byte ceiling and the served decode are measured "
                         "on the same rows in one run")
    ap.add_argument("--length-search", type=int, default=0, metavar="K",
                    help="offer candidate spans of every length up to K instead of "
                         "only the value's own length, which is what a selector "
                         "without the answer actually faces")
    ap.add_argument("--len-min", type=int, default=1, metavar="L",
                    help="with --length-search, the shortest candidate length to "
                         "offer: a grammar can declare a slot's plausible width, "
                         "and this measures what that declaration is worth")
    ap.add_argument("--mean-score", action="store_true",
                    help="score a candidate by its mean log-probability per byte "
                         "rather than its total, without which a search over "
                         "lengths always prefers the shortest candidate")
    ap.add_argument("--via-selector", action="store_true",
                    help="also ask tool_system/spanselect.py what it would choose, so "
                         "the shipping module and this measurement are compared on the "
                         "same rows rather than assumed to agree")
    ap.add_argument("--boundary", action="store_true",
                    help="also rank the best candidates by what the literal after "
                         "the slot costs, which means feeding each one to the model: "
                         "the only signal that tells a value from a prefix of it")
    ap.add_argument("--boundary-tail", type=int, default=3, metavar="K",
                    help="how many literal bytes after the slot to score")
    ap.add_argument("--boundary-mix", action="store_true",
                    help="average the boundary score with the candidate's own bytes "
                         "instead of replacing one with the other: the two answer "
                         "different questions - how likely these bytes are here, and "
                         "whether the template's continuation follows them")
    ap.add_argument("--boundary-top", type=int, default=64, metavar="M",
                    help="rescore only the M best candidates by their own bytes, "
                         "0 for all of them")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--runlog", default=RUNLOG)
    a = ap.parse_args()
    return a


def _setup(a):
    dev = (("cuda" if torch.cuda.is_available() else "cpu")
           if a.device == "auto" else a.device)
    carry = a.carry or a.window
    model, _ck, _kw, pidx = T.load_model(a.ckpt, dev)
    model.window = a.window
    model.carry = carry
    model.win_kv = carry
    for blk in model.blocks:
        blk.window = a.window
    model.eval()

    rows = [json.loads(l_) for l_ in open(a.val, encoding="utf-8")]
    return model, dev, carry, pidx, rows


def _print_report(a, value, template, first_ranks, per_family, rows_scored, tf_exact, div_value, div_template, greedy_exact, spans_copied, rows_copied_for_grounding, spans_copied_ok_g, spans_copied_ok_p, rows_grounded_ok, rows_plain_ok, spans_computed, span_ranks, span_candidates, selector_hits, selector_considered, boundary_hits, boundary_pool, spans_outside_width, rows_total=0, rows_no_value=0, rows_no_span=0):
    if value is None:
        print("no row carried a value to rank: %d rows, %d without values, "
              "%d whose value was not in the target"
              % (rows_total, rows_no_value, rows_no_span))
        return 2

    print("copy ceiling: %s at window %d, depth %.2f, %d rows scored"
          % (os.path.basename(a.ckpt), a.window, a.depth, rows_scored))
    print("  the bytes that had to be read (n=%d)" % value["n"])
    print("    first      %5.1f%%   top5 %5.1f%%   top20 %5.1f%%   "
          "top100 %5.1f%%   median rank %d"
          % (value["top1_pct"], value["top5_pct"], value["top20_pct"],
             value["top100_pct"], value["median"]))
    print("  the template around them (n=%d)" % template["n"])
    print("    first      %5.1f%%   top5 %5.1f%%   top20 %5.1f%%   "
          "top100 %5.1f%%   median rank %d"
          % (template["top1_pct"], template["top5_pct"], template["top20_pct"],
             template["top100_pct"], template["median"]))
    print("  first value byte in reach: first %4.1f%%   top20 %4.1f%%"
          % (100.0 * sum(1 for r in first_ranks if r <= 1) / max(1, len(first_ranks)),
             100.0 * sum(1 for r in first_ranks if r <= 20) / max(1, len(first_ranks))))
    for fam in sorted(per_family):
        bucket = rank_buckets(per_family[fam])
        print("    %-10s n=%4d  first %5.1f%%  top20 %5.1f%%  median %d"
              % (fam, bucket["n"], bucket["top1_pct"], bucket["top20_pct"],
                 bucket["median"]))

    print("  the target as a whole (n=%d rows)" % rows_scored)
    print("    exact under the true prefix:        %5.1f%%"
          % (100.0 * tf_exact / max(1, rows_scored)))
    print("    first divergence inside a value:    %5.1f%%"
          % (100.0 * div_value / max(1, rows_scored)))
    print("    first divergence in the template:   %5.1f%%"
          % (100.0 * div_template / max(1, rows_scored)))
    if a.greedy:
        print("    emitted from the document alone:    %5.1f%% exact"
              % (100.0 * greedy_exact / max(1, rows_scored)))

    if spans_copied:
        print("  if a value could only be built from the document's own bytes")
        print("    copied values (n=%d spans in %d rows)"
              % (spans_copied, rows_copied_for_grounding))
        print("      grounded in the evidence:      %5.1f%% of spans   "
              "%5.1f%% of rows"
              % (100.0 * spans_copied_ok_g / spans_copied,
                 100.0 * rows_grounded_ok / rows_copied_for_grounding))
        print("      as the model emits it today:   %5.1f%% of spans   "
              "%5.1f%% of rows"
              % (100.0 * spans_copied_ok_p / spans_copied,
                 100.0 * rows_plain_ok / rows_copied_for_grounding))
        print("    computed values (n=%d spans): no span carries them, so an "
              "evidence rule cannot reach them" % spans_computed)
        if span_ranks:
            print("      picked as a span, scored by all its bytes at once:")
            print("        first %5.1f%%   top3 %5.1f%%   median rank %d   "
                  "(of about %d candidates)"
                  % (100.0 * sum(1 for r in span_ranks if r == 1)
                     / len(span_ranks),
                     100.0 * sum(1 for r in span_ranks if r <= 3)
                     / len(span_ranks),
                     sorted(span_ranks)[len(span_ranks) // 2],
                     sum(span_candidates) // len(span_candidates)))
        if selector_hits:
            print("        the shipping selector chose the gold span %5.1f%% "
                  "of %d spans (mean %d candidates)"
                  % (100.0 * sum(selector_hits) / len(selector_hits),
                     len(selector_hits),
                     sum(selector_considered) // len(selector_considered)))
        if boundary_pool:
            print("        the boundary test chose the gold span %5.1f%% of the %d "
                  "spans it was timed on, out of %d spans inside the width "
                  "(the gold was in its pool %5.1f%% of the time)"
                  % (100.0 * sum(boundary_hits) / max(1, len(boundary_hits)),
                     len(boundary_hits), len(boundary_pool),
                     100.0 * sum(boundary_pool) / len(boundary_pool)))
        if spans_outside_width:
            print("      outside the declared width (n=%d spans): a selector could "
                  "not choose them at all" % spans_outside_width)

    return 0


def _write_report(a, carry, value, template, first_ranks, per_family, rows_scored, tf_exact, div_value, div_template, greedy_exact, spans_copied, rows_copied_for_grounding, spans_copied_ok_g, spans_copied_ok_p, rows_grounded_ok, rows_plain_ok, spans_computed, span_ranks, span_candidates, selector_hits, selector_considered, boundary_hits, boundary_pool, spans_outside_width):
    report = {
        "ckpt": a.ckpt, "val": a.val, "window": a.window, "carry": carry,
        "depth": a.depth, "rows": rows_scored,
        "tf_exact_pct": round(100.0 * tf_exact / max(1, rows_scored), 1),
        "div_value_pct": round(100.0 * div_value / max(1, rows_scored), 1),
        "div_template_pct": round(100.0 * div_template / max(1, rows_scored), 1),
        "greedy_exact_pct": (round(100.0 * greedy_exact / max(1, rows_scored), 1)
                             if a.greedy else None),
        "value": value, "template": template,
        "first_value_top1_pct": (100.0 * sum(1 for r in first_ranks if r <= 1)
                                 / max(1, len(first_ranks))),
        "first_value_top20_pct": (100.0 * sum(1 for r in first_ranks if r <= 20)
                                  / max(1, len(first_ranks))),
        "grounded_spans": spans_copied,
        "grounded_span_pct": (round(100.0 * spans_copied_ok_g / spans_copied, 1)
                              if spans_copied else None),
        "plain_span_pct": (round(100.0 * spans_copied_ok_p / spans_copied, 1)
                           if spans_copied else None),
        "grounded_row_pct": (round(100.0 * rows_grounded_ok
                                   / max(1, rows_copied_for_grounding), 1)
                             if spans_copied else None),
        "plain_row_pct": (round(100.0 * rows_plain_ok
                                / max(1, rows_copied_for_grounding), 1)
                          if spans_copied else None),
        "span_first_pct": (round(100.0 * sum(1 for r in span_ranks if r == 1)
                                 / len(span_ranks), 1) if span_ranks else None),
        "span_top3_pct": (round(100.0 * sum(1 for r in span_ranks if r <= 3)
                                / len(span_ranks), 1) if span_ranks else None),
        "span_candidates_per_span": (sum(span_candidates) // len(span_candidates)
                                     if span_candidates else None),
        "selector_exact_pct": (round(100.0 * sum(selector_hits)
                                     / len(selector_hits), 1)
                               if selector_hits else None),
        "boundary_first_pct": (round(100.0 * sum(boundary_hits)
                                     / len(boundary_hits), 1)
                               if boundary_hits else None),
        "boundary_pool_pct": (round(100.0 * sum(boundary_pool)
                                    / len(boundary_pool), 1)
                              if boundary_pool else None),
        "spans_outside_width": spans_outside_width,
        "length_search": a.length_search,
        "computed_spans": spans_computed,
        "by_family": {f: rank_buckets(per_family[f]) for f in per_family},
    }
    out = a.out or "/data/ornith-byte/xctx/copyceil-%s.json" % (
        a.tag or os.path.basename(a.ckpt).replace(".pt", ""))
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print("wrote %s" % out)
    ledger.append({
        "at": __import__("datetime").datetime.now().astimezone()
              .isoformat(timespec="seconds"),
        "tag": a.tag or "copy-ceiling", "kind": "copy-ceiling",
        "ckpt": a.ckpt, "val": a.val, "window": a.window,
        "depth": a.depth, "rows": rows_scored,
        "value_top1_pct": round(value["top1_pct"], 1),
        "value_top20_pct": round(value["top20_pct"], 1),
        "value_median_rank": value["median"],
        "template_top1_pct": round(template["top1_pct"], 1),
        "grounded_row_pct": report["grounded_row_pct"],
        "plain_row_pct": report["plain_row_pct"],
        "computed_spans": spans_computed,
    }, a.runlog)


def main():
    a = _parse_args()
    model, dev, carry, pidx, rows = _setup(a)
    if a.limit:
        rows = rows[:a.limit]

    value_ranks, template_ranks, first_ranks = [], [], []
    rows_scored, rows_no_value, rows_no_span = 0, 0, 0
    tf_exact = div_value = div_template = greedy_exact = 0
    spans_copied = spans_copied_ok_g = spans_copied_ok_p = 0
    spans_computed = 0
    rows_copied_for_grounding = rows_grounded_ok = rows_plain_ok = 0
    span_ranks, span_candidates = [], []
    selector_hits, selector_considered = [], []
    boundary_hits, boundary_pool = [], []
    spans_outside_width = 0
    per_family = {}
    for index, row in enumerate(rows):
        if index and index % 40 == 0:
            print("  %d/%d" % (index, len(rows)), flush=True)
        values = row.get("values") or []
        if not values:
            rows_no_value += 1
            continue
        question = row.get("question", "")
        budget = max(0, a.window - len(question) - 1)
        text = W.around_answer(row, budget, a.depth)
        want = bytes(row.get("target", ""), "utf-8")
        if not want:
            continue
        keep = scored_positions(want, values)
        if not keep:
            rows_no_span += 1
            continue
        prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
        ids = torch.tensor([prompt + list(want[:-1])], device=dev,
                           dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
        start = len(prompt) - 1
        head = logits[0, start:start + len(want)]
        ranks = ranks_at(head, want, keep)
        value_ranks.extend(ranks)
        first_ranks.append(ranks[0])
        other = [i for i in range(len(want)) if i not in set(keep)]
        template_ranks.extend(ranks_at(head, want, other))
        fam = row.get("family", "?")
        per_family.setdefault(fam, []).extend(ranks)
        rows_scored += 1

        # Evidence-carrying values. A copyable value can be assembled only from
        # bytes the document shows, so a walk grounded in the document is the
        # ceiling of a decoder that refuses to emit a value it did not read. A
        # value the document does not contain at all - an aggregation's total -
        # cannot be grounded by any walk, so it is counted apart rather than
        # scored as a failure; that distinction is the difference between a rule
        # that enforces reading and a rule that makes a whole task impossible.
        doc_bytes = bytes(text, "utf-8")
        spans = value_spans(want, values)
        log_probs = torch.log_softmax(head, dim=-1)
        grounded_ok = plain_ok = row_copied = 0
        for at, end, gold in spans:
            if doc_bytes.find(gold) < 0:
                spans_computed += 1
                continue
            spans_copied += 1
            row_copied += 1
            if walk(head, at, len(gold), doc_bytes) == gold:
                spans_copied_ok_g += 1
                grounded_ok += 1
            if plain_walk(head, at, len(gold)) == gold:
                spans_copied_ok_p += 1
                plain_ok += 1
            room = len(want) - at
            if a.length_search:
                lo, hi = a.len_min, min(a.length_search, room)
            else:
                lo = hi = len(gold)
            # A selector can only choose a value its declared width admits, so a gold
            # outside the width is not a candidate at all and cannot be ranked.
            # Scoring it anyway inflated the width curve by rewarding a long gold
            # against short candidates; counting it as a miss would understate the
            # width instead. It is reported apart, because it measures how many values
            # a width makes unanswerable rather than how well the width chooses.
            if not width_admits(gold, lo, hi):
                spans_outside_width += 1
            else:
                cands = candidate_spans_search(doc_bytes, lo, hi, room=room)
                rank, considered = rank_spans(log_probs, at, gold, cands, room=room,
                                              mean=a.mean_score)
                span_ranks.append(rank)
                span_candidates.append(considered)
                if a.via_selector:
                    chosen, weighed = spanselect_pick(
                        log_probs, at, doc_bytes, lo, hi, a.mean_score)
                    selector_hits.append(1 if chosen == gold else 0)
                    selector_considered.append(weighed)
                if a.boundary:
                    # The literal the template puts after the slot is known without
                    # knowing the value's length, so a boundary test does not read
                    # the answer to ask its question. A slot that ends the command has
                    # no text after it, and that is not a blind spot: the terminator
                    # is the anchor, because the model still has to say the command
                    # stopped there.
                    literal = list(want[at + len(gold):
                                        at + len(gold) + a.boundary_tail])
                    if not literal:
                        literal = [10]
                    pool = sorted(cands,
                                  key=lambda c: -own_score(log_probs, at, c,
                                                           a.mean_score))
                    if a.boundary_top:
                        pool = pool[:a.boundary_top]
                    if literal and gold in pool:
                        boundary_pool.append(1)
                        scored = boundary_scores(model, torch, pidx, dev, prompt,
                                                 want, at, pool, literal)
                        if a.boundary_mix:
                            # The shipping selector makes this decision, so the number
                            # printed is produced by tool_system/spanselect.py rather
                            # than by a second copy of the same arithmetic (plan 2.15).
                            pick = spanselect.choose(
                                doc_bytes, spanselect.declare(lo, hi),
                                own=lambda c: own_score(log_probs, at, c,
                                                        a.mean_score),
                                boundary=lambda c: scored[c],
                                spans=pool).span
                        else:
                            pick = max(pool, key=lambda c: scored[c])
                        boundary_hits.append(1 if pick == gold else 0)
                    else:
                        boundary_pool.append(0)
        if row_copied:
            rows_copied_for_grounding += 1
            if grounded_ok == row_copied:
                rows_grounded_ok += 1
            if plain_ok == row_copied:
                rows_plain_ok += 1

        # Per-byte skill is not whole-target skill, and the gap between them is
        # the whole question: a model can prefer every value byte given the true
        # prefix and still never emit the target, because its own earlier bytes
        # send it somewhere else. So the row is scored three ways at once - the
        # bytes, the whole target under the true prefix, and the target it emits
        # from nothing but the document - and the first divergence says whether
        # the break is at the value or somewhere in the template.
        got = head.argmax(-1).tolist()
        first_bad = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w),
                         None)
        if first_bad is None:
            tf_exact += 1
        elif first_bad in set(keep):
            div_value += 1
        else:
            div_template += 1
        if a.greedy:
            emitted = W.greedy(model, prompt, dev, len(want) + 24)
            if W.normalise(emitted) == W.normalise(row.get("target", "")):
                greedy_exact += 1

    value = rank_buckets(value_ranks)
    template = rank_buckets(template_ranks)
    _args = (value, template, first_ranks, per_family, rows_scored, tf_exact, div_value, div_template, greedy_exact, spans_copied, rows_copied_for_grounding, spans_copied_ok_g, spans_copied_ok_p, rows_grounded_ok, rows_plain_ok, spans_computed, span_ranks, span_candidates, selector_hits, selector_considered, boundary_hits, boundary_pool, spans_outside_width)
    rc = _print_report(a, *_args, len(rows), rows_no_value, rows_no_span)
    if rc:
        return rc
    return _write_report(a, carry, *_args)


if __name__ == "__main__":
    sys.exit(main())
