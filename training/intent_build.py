"""Intent/long-example data building for train_intent.

Split out so train_intent.py stays the trainer (geometry, loss, loop)
and the corpus shaping lives in one reviewable place. train_intent
imports these names back, so `train_intent.long_budget` and friends -
the paths eval_window and the suites read - are unchanged.
"""
import json
import os
import random

TOOL_PREFIX = b"\ntool> "
from constants import EOT  # noqa: F401  (single definition in model/constants.py)


def enc(row):
    b = bytes(row["text"], "utf-8") + TOOL_PREFIX + bytes(row["target"], "utf-8")
    return list(b) + [10, EOT]


def build_streams(path, seq_len, rng):
    rows = [json.loads(l) for l in open(path)]
    ids_pool = []
    for r in rows:
        ids_pool.append(enc(r))
    streams = []
    cur = [EOT]
    i = 0
    while True:
        if i >= len(ids_pool) and len(cur) > 1:
            if len(cur) < seq_len:
                cur = cur + [EOT] * (seq_len - len(cur))
            streams.append(cur[:seq_len])
            break
        ex = ids_pool[i]
        i += 1
        if len(cur) + len(ex) > seq_len:
            if len(cur) > 1:
                cur = cur + [EOT] * (seq_len - len(cur))
                streams.append(cur[:seq_len])
            cur = [EOT]
        cur = cur + ex
    return streams, rows


def long_budget(seq, question, target, window=0):
    """Bytes of document that fit in one long example, exactly.

    The layout is [EOT] doc \\n question \\ntool> target \\n [EOT], so the budget is
    whatever is left after the parts that cannot be dropped. A budget below the
    minimum means the question and the target alone do not fit, and the caller
    drops the row rather than teaching a truncated command.

    `window` is the reach, and it binds before the sequence does: the question
    sits at the end of the example, so a document longer than the window minus
    the question puts the answer-bearing line further back than the model can
    attend. The first S2 attempt used the sequence as the budget, which left
    about half its draws showing an answer it could not see - training a model to
    answer from nothing, and then reading the result as if it were about reach.
    """
    used = 1 + 1 + len(question) + len(TOOL_PREFIX) + len(target) + 2
    room = seq - used
    if window:
        room = min(room, window - len(question) - 1 - len(TOOL_PREFIX))
    return room


def long_slice(doc, budget, at, rng):
    """The document window one long example is built from.

    Split out from long_example so the window can be checked directly: a reader
    shown page one of a 30 KB lease never learns to reach the end of one, and a
    reader shown only the page before the question never learns to search. With
    `at` the window is placed so the answer sits at a uniformly drawn depth
    inside it; without one (control and negative rows) it takes the tail, which
    is what the eval shows the decoder for the same row.
    """
    if at is None:
        return doc[-budget:] if len(doc) > budget else doc
    at = max(0, min(int(at), max(0, len(doc) - 1)))
    deep = min(len(doc), budget)
    lo = max(0, at - deep + 1)
    hi = min(at, max(0, len(doc) - deep))
    start = rng.randint(lo, hi) if hi >= lo else lo
    return doc[start:start + deep]


def value_mask(body, prompt_len, values):
    """One on the target bytes that had to be read out of the document.

    The template around the answer is 27 of the target's 35 bytes and the stage
    already knows it, so a loss over the whole target spends most of its gradient
    there - the same dilution item 10 measured at short range, where the model
    learned the shape of a command and never the value inside it. This asks for
    the value alone: the price, the item, the person with the day, whichever
    bytes the generator says were read out of the page. The two bytes that end
    the target stay supervised so the stage still learns where a command stops.

    None when the row has nothing to read - a control or a negative - because the
    caller then keeps the whole target: those rows exist to hold the echo and the
    abstain behaviour, and asking them for a value they do not contain would
    leave them with no gradient at all.
    """
    spans = []
    blob = bytes(body)   # the body arrives as byte values, one per position
    for value in values or ():
        needle = str(value).encode("utf-8")
        if not needle:
            continue
        at = blob.find(needle)
        while at >= 0:
            spans.append((at, at + len(needle)))
            at = blob.find(needle, at + 1)
    if not spans:
        return None
    mask = [0] * (prompt_len + len(body) + 2)
    for start, end in spans:
        for i in range(start, end):
            mask[prompt_len + i] = 1
    mask[-2] = mask[-1] = 1
    return mask


def long_example(row, seq, rng, window=0, value_only=False):
    """One long-document example and its loss mask, or None if it cannot fit.

    The mask is one on the target bytes and on the two bytes that end them, and
    zero everywhere else. The document is context to read, not text to learn to
    write: supervising it would spend most of the gradient on leases and notices,
    which is both most of the bytes and none of the task. `value_only` narrows
    the same mask again, to the bytes that were read, where the corpus recorded
    them.
    """
    doc = row.get("text", "")
    question = row.get("question", "")
    target = row.get("target", "")
    budget = long_budget(seq, question, target, window)
    if budget < 16:
        return None
    tail = long_slice(doc, budget, row.get("answer_at"), rng)
    prompt = (list(tail.encode("utf-8")) + [10]
              + list(question.encode("utf-8")) + list(TOOL_PREFIX))
    body = list(target.encode("utf-8"))
    ids = [EOT] + prompt + body + [10, EOT]
    # position j predicts ids[j+1], so the first supervised position is the last
    # prompt byte's position and the run of ones is the target plus its terminator
    mask = [0] * len(prompt) + [1] * (len(body) + 2)
    if value_only:
        asked = value_mask(body, len(prompt), row.get("values"))
        if asked is not None:
            mask = asked
    if len(ids) > seq:
        return None
    ids = ids + [EOT] * (seq - len(ids))
    mask = mask + [0] * (seq - 1 - len(mask))
    return ids, mask


def long_pool(path, seq, rng, window=0, value_only=False):
    """Every row of a long-document corpus as (ids, mask).

    Returns the pool, the row count and how many rows did not fit, so a run
    record can say "1,600 of 1,605" instead of quietly training on fewer
    documents than it claims.
    """
    rows = [json.loads(l) for l in open(path)]
    pool, skipped = [], 0
    for row in rows:
        made = long_example(row, seq, rng, window, value_only)
        if made is None:
            skipped += 1
            continue
        pool.append(made)
    return pool, len(rows), skipped


