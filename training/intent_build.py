"""Intent/long-example data building for train_intent.

Split out so train_intent.py stays the trainer (geometry, loss, loop)
and the corpus shaping lives in one reviewable place. train_intent
imports these names back, so `train_intent.long_budget` and friends -
the paths eval_window and the suites read - are unchanged.
"""
import json

TOOL_PREFIX = b"\ntool> "
from constants import EOT  # noqa: F401  (single definition in model/constants.py)


def enc(row):
    b = bytes(row["text"], "utf-8") + TOOL_PREFIX + bytes(row["target"], "utf-8")
    return list(b) + [10, EOT]


_INFER_TEMPLATES = None


def _templates():
    """Templates used only to infer slot values for rows that lack `values`.

    OOV corpora record `text` and `target` but not the value span; the canonical
    command still aligns to a registry phrasing table, so its slot values can be
    recovered without a model. Import errors leave the inference empty and
    callers fall back to supervising the whole target, keeping this helper
    usable in the stripped training test environment.
    """
    global _INFER_TEMPLATES
    if _INFER_TEMPLATES is not None:
        return _INFER_TEMPLATES
    templates = []
    try:
        from organ.decoder import battery_templates
        templates.extend(battery_templates())
    except Exception:
        pass
    try:
        from organ.hybrid import templates_from_specs
        import os as _os
        root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        reg = _os.path.join(root, "tool_system", "rebartools",
                            "tools_registry.json")
        with open(reg, encoding="utf-8") as fh:
            tools = json.load(fh).get("tools", [])
        templates.extend(templates_from_specs(tools))
    except Exception:
        pass
    _INFER_TEMPLATES = templates
    return templates


def infer_values(target):
    """Slot values of a canonical target, when the row did not record them."""
    try:
        from organ.hybrid import align
        got = align(target or "", _templates())
        return list(got[1]) if got else []
    except Exception:
        return []


def _row_values(row, infer_unmarked=False):
    values = row.get("values")
    if values:
        return list(values)
    one = row.get("value")
    if one:
        return [one]
    # Base intent rows do not carry a `values` field. Inferring slot spans for
    # them would turn the whole corpus into a value-only objective, which
    # erases the template signal the checkpoint already has (measured: clean
    # val 82.3% -> 15.8% after 300 steps). OOV-generated rows are marked and
    # are the rows the value-only mask is for; unmarked rows keep the whole
    # target, matching `value_mask`'s None fallback.
    if infer_unmarked or str(row.get("kind", "")).lower().startswith("oov"):
        return infer_values(row.get("target", ""))
    return []


def _short_supervised(row, values):
    """Indices inside one packed example that value-only short loss scores.

    The example layout matches `enc`: `<text><TOOL_PREFIX><target>[10, EOT]`.
    With recorded (or template-inferred) slot values, only the value bytes and
    the two terminator bytes are scored; rows with no slot values supervise the
    whole target body plus the terminators, exactly as the long-document
    `value_mask` does. Prompt bytes are never scored.
    """
    text = bytes(row.get("text", ""), "utf-8")
    body = bytes(row.get("target", ""), "utf-8")
    bstart = len(text) + len(TOOL_PREFIX)
    body_supervised = set()
    for value in values or ():
        needle = str(value).encode("utf-8")
        if not needle:
            continue
        at = body.find(needle)
        while at >= 0:
            body_supervised.update(range(at, at + len(needle)))
            at = body.find(needle, at + 1)
    if not body_supervised:
        body_supervised.update(range(len(body)))
    supervised = {bstart + i for i in body_supervised}
    # [10, EOT] teaches termination; it stays scored so the stage learns where
    # a command stops, not just which value fills the slot.
    supervised.add(bstart + len(body))
    supervised.add(bstart + len(body) + 1)
    return supervised


def _short_aux_pairs(row, values, base, seq_len):
    """(query position, source key position) pairs for pointer supervision.

    `base` is the stream index of this example's leading EOT (the stream's own
    EOT for the first example, the previous example's final EOT afterwards).
    The short layout is EOT + text + TOOL_PREFIX + target + [10, EOT], so for a
    value at text offset `vs` and target-body offset `at`, query
    `base + prompt_len + at + k` predicts target byte `at + k` and its source
    key is `base + vs + k` - the same coordinate convention as
    `ptr_aux_targets`, offset for packed streams. Values absent from the
    source or target simply get no pointer target.
    """
    text = bytes(row.get("text", ""), "utf-8")
    body = bytes(row.get("target", ""), "utf-8")
    prompt_len = len(text) + len(TOOL_PREFIX)
    pairs = []
    for value in values or ():
        needle = str(value).encode("utf-8")
        if not needle:
            continue
        vs = text.find(needle)
        at = body.find(needle)
        if vs < 0 or at < 0:
            continue
        for k in range(len(needle)):
            q = base + prompt_len + at + k
            src = base + vs + k
            if 0 <= q < seq_len and 0 <= src:
                pairs.append((q, src))
    return pairs


def build_streams(path, seq_len, rng, skipped=None, value_only=False,
                  want_masks=False, want_aux=False, mask_policy=None):
    """Pack rows into fixed-length streams without ever truncating an example.

    A stream is `[EOT]` followed by whole examples, padded with EOT. The old loop
    appended an example larger than the sequence and cut the next stream at
    `seq_len`, which kept the prompt and dropped the target: the model was trained
    to stop before the command it was supposed to write. An example that cannot
    fit even alone in a stream is skipped instead, and its index is appended to
    `skipped` when the caller passes a list, so a run can report what it lost
    rather than quietly training on fewer rows than it claims. An empty corpus
    returns no streams rather than indexing an empty pool. With `want_masks` /
    `want_aux`, the return is extended with aligned mask and pointer-target
    lists, in that order, one per stream. `mask_policy` selects a per-call
    policy for every stream this call builds (mixed corpora call it once per
    pool): `full` scores every byte (clean replay), `value` scores slot-value
    bytes plus terminators, `target` scores the whole target body plus
    terminators, and `None` keeps the original `value_only` behavior.
    """
    seq_len = int(seq_len)
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2 (an EOT and one byte), got %d"
                         % seq_len)
    if mask_policy is not None and mask_policy not in ("full", "value", "target"):
        raise ValueError("mask_policy must be one of full/value/target/None, "
                         "got %r" % (mask_policy,))
    rows = [json.loads(l_) for l_ in open(path)]
    pool = [enc(r) for r in rows]
    use_value = bool(value_only or mask_policy == "value")
    use_target = mask_policy == "target"
    mask_values = ([_row_values(r) for r in rows] if use_value else None)
    aux_values = ([_row_values(r, infer_unmarked=True) for r in rows]
                  if want_aux else mask_values)
    sup_sets = ([_short_supervised(r, vals)
                 for r, vals in zip(rows, mask_values)]
                if use_value else
                ([_short_supervised(r, []) for r in rows]
                 if use_target else None))
    streams = []
    masks = []
    auxes = []
    # `cur.extend` appends in place rather than `cur = cur + ex`, which copied
    # the whole growing stream on every example and made packaging quadratic
    # in the stream length. A list, not a bytearray: EOT is 256, one past the
    # byte range, so the ids are not bytes. The emitted ids are the same ones
    # the concatenating loop produced.
    cur = [EOT]
    cur_mask = [0] * (seq_len - 1)
    cur_aux = [-1] * seq_len
    for index, ex in enumerate(pool):
        if len(ex) + 1 > seq_len:
            # One EOT always leads a stream, so this example cannot fit even
            # alone. Keeping it would truncate the target away.
            if skipped is not None:
                skipped.append(index)
            continue
        if len(cur) + len(ex) > seq_len:
            if len(cur) > 1:
                streams.append(list(cur) + [EOT] * (seq_len - len(cur)))
                if want_masks:
                    masks.append(list(cur_mask) if (use_value or use_target)
                                 else [1] * (seq_len - 1))
                if want_aux:
                    auxes.append(list(cur_aux))
            cur = [EOT]
            cur_mask = [0] * (seq_len - 1)
            cur_aux = [-1] * seq_len
        start = len(cur)
        cur.extend(ex)
        if use_value or use_target:
            for token_index in sup_sets[index]:
                pos = start + token_index - 1
                if 0 <= pos < seq_len - 1:
                    cur_mask[pos] = 1
        if want_aux:
            for q, src in _short_aux_pairs(
                    rows[index], aux_values[index], start - 1, seq_len):
                cur_aux[q] = src
    if len(cur) > 1:
        streams.append(list(cur) + [EOT] * (seq_len - len(cur)))
        if want_masks:
            masks.append(list(cur_mask) if (use_value or use_target)
                         else [1] * (seq_len - 1))
        if want_aux:
            auxes.append(list(cur_aux))
    extra = []
    if want_masks:
        extra.append(masks)
    if want_aux:
        extra.append(auxes)
    return (streams, rows, *extra)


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


def ptr_aux_targets(tail, prompt_len, body, values):
    """Pointer supervision: per stream position, the source position to copy from.

    For each recorded value, its first occurrence in the shown document
    window is the source; the matching occurrence in the target body is
    the query side. Position p predicts ids[p+1], so the query predicting
    body byte (at+k) sits at plen+at+k and must attend key vs+k (whose
    next byte is that value byte). Positions without a value stay -1:
    the mixed LM loss still trains them, this only adds a direct signal
    where the read-out is known -- the pointer otherwise learns from the
    diluted mixture gradient alone.
    """
    aux = [-1] * (1 + prompt_len + len(body) + 2)
    if not values:
        return aux
    tail_b = bytes(tail)
    blob = bytes(body)
    for value in values:
        needle = str(value).encode("utf-8")
        if not needle:
            continue
        vs = tail_b.find(needle)
        at = blob.find(needle)
        if vs < 0 or at < 0:
            continue
        for k in range(len(needle)):
            q = prompt_len + at + k
            if 0 <= q < len(aux):
                aux[q] = vs + k
    return aux


def long_example(row, seq, rng, window=0, value_only=False, want_aux=True):
    """One long-document example and its loss mask, or None if it cannot fit.

    The mask is one on the target bytes and on the two bytes that end them, and
    zero everywhere else. The document is context to read, not text to learn to
    write: supervising it would spend most of the gradient on leases and notices,
    which is both most of the bytes and none of the task. `value_only` narrows
    the same mask again, to the bytes that were read, where the corpus recorded
    them.

    `want_aux` is the pointer-supervision target: a full seq-length Python list
    of source positions, which is ~196 KB per row at seq 8192 and is pure waste
    when the run has no pointer aux weight. It defaults to True so every existing
    caller keeps the exact tuple it had; a caller that does not need it passes
    False and gets None in that slot instead of paying for the build.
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
    if want_aux:
        aux = ptr_aux_targets([b for b in tail.encode("utf-8")], len(prompt),
                              body, row.get("values"))
        aux = aux + [-1] * (seq - len(aux))
    else:
        aux = None
    return ids, mask, aux


def long_pool(path, seq, rng, window=0, value_only=False, want_aux=True):
    """Every row of a long-document corpus as (ids, mask, aux).

    Returns the pool, the row count and how many rows did not fit, so a run
    record can say "1,600 of 1,605" instead of quietly training on fewer
    documents than it claims.

    `want_aux` is forwarded to long_example: a run without pointer aux weight
    asks for False and stores no seq-length target per row.
    """
    rows = [json.loads(l_) for l_ in open(path)]
    pool, skipped = [], 0
    for row in rows:
        made = long_example(row, seq, rng, window, value_only, want_aux)
        if made is None:
            skipped += 1
            continue
        pool.append(made)
    return pool, len(rows), skipped
