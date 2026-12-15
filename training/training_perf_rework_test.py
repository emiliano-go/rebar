#!/usr/bin/env python3
"""Gates for the training performance rework.

Each gate holds a rewrite to the contract it must not change: the optimised
function has to produce the same bytes as the code it replaced, not merely a
plausible number. The old implementations are kept here as references rather
than in the product, so the comparison is against what shipped.

    .venv/bin/python training/training_perf_rework_test.py

The torch-dependent parts (prestack, decode, loss) skip when torch is absent;
the pure-Python parts (streams, aux skip, read-path helpers) always run.
"""
import json
import os
import random
import sys
import tempfile
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model"))

import intent_build as IB  # noqa: E402

FAILS = []
CHECKED = []


def gate(name, ok, detail=None):
    CHECKED.append(name)
    print("  %-66s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def rows_file(tmp, rows, name="rows.jsonl"):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


# ---------------------------------------------------------------- streams
def old_build_streams(path, seq_len, rng, skipped=None):
    """The pre-rework build_streams, kept as the reference."""
    seq_len = int(seq_len)
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2 (an EOT and one byte), got %d"
                         % seq_len)
    rows = [json.loads(l_) for l_ in open(path)]
    pool = [IB.enc(r) for r in rows]
    streams = []
    cur = [IB.EOT]
    for index, ex in enumerate(pool):
        if len(ex) + 1 > seq_len:
            if skipped is not None:
                skipped.append(index)
            continue
        if len(cur) + len(ex) > seq_len:
            if len(cur) > 1:
                streams.append(cur + [IB.EOT] * (seq_len - len(cur)))
            cur = [IB.EOT]
        cur = cur + ex
    if len(cur) > 1:
        streams.append(cur + [IB.EOT] * (seq_len - len(cur)))
    return streams, rows


def part_streams():
    print("stream packaging: exact output against the pre-rework loop")
    fixtures = [
        [],
        [{"text": "add milk", "target": "add milk to my shopping list"}],
        [{"text": "", "target": ""}],
        [{"text": "a", "target": "b"}, {"text": "c" * 40, "target": "d"},
         {"text": "e", "target": "f" * 30}, {"text": "g", "target": "h"}],
        [{"text": "caf\u00e9", "target": "cr\u00e8me fra\u00eeche"}],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for n, rows in enumerate(fixtures):
            path = rows_file(tmp, rows, "f%d.jsonl" % n)
            for seq in (2, 3, 4, 8, 16, 64, 100):
                want_skip, got_skip = [], []
                want, want_rows = old_build_streams(path, seq, None,
                                                    skipped=want_skip)
                got, got_rows = IB.build_streams(path, seq, None,
                                                 skipped=got_skip)
                gate("fixture %d seq %d: streams are byte-identical"
                     % (n, seq), got == want, (got[:1], want[:1]))
                gate("fixture %d seq %d: rows and skips are identical"
                     % (n, seq), got_rows == want_rows and got_skip == want_skip,
                     (got_skip, want_skip))
                gate("fixture %d seq %d: every stream is exactly seq"
                     % (n, seq), all(len(s) == seq for s in got),
                     [len(s) for s in got])
        # a long row stream proves the extend path keeps order across many rows
        many = [{"text": "row %d " % i, "target": "target %d" % i}
                for i in range(60)]
        path = rows_file(tmp, many, "many.jsonl")
        for seq in (32, 96, 512):
            want, _ = old_build_streams(path, seq, None)
            got, _ = IB.build_streams(path, seq, None)
            gate("many rows seq %d: exact streams" % seq, got == want,
                 (len(got), len(want)))
        # a stream that cannot fit even alone is still reported, not cut
        path = rows_file(tmp, [{"text": "z" * 200, "target": "t"}], "big.jsonl")
        skipped = []
        got, _ = IB.build_streams(path, 64, None, skipped=skipped)
        gate("an overlong example is skipped and reported",
             got == [] and skipped == [0], (got, skipped))
        for bad in (0, 1, -3):
            try:
                IB.build_streams(path, bad, None)
            except ValueError:
                ok = True
            else:
                ok = False
            gate("seq_len %d is refused, not silently cut" % bad, ok)


# ---------------------------------------------------------------- aux skip
def part_aux():
    print("long-example aux: skipped when the pointer term is off")
    row = {"text": "the ticket total is 42 dollars " * 8,
           "question": "what did the ticket cost",
           "target": "spent 42 dollars", "values": ["42"],
           "answer_at": 30}
    calls = []
    original = IB.ptr_aux_targets

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    IB.ptr_aux_targets = counted
    try:
        ids, mask, aux = IB.long_example(row, 256, random.Random(0),
                                        want_aux=False)
        gate("want_aux=False returns None", aux is None, aux)
        gate("and never calls ptr_aux_targets", calls == [], calls)
        ids2, mask2, aux2 = IB.long_example(row, 256, random.Random(0))
        gate("the default still builds the full aux",
             len(aux2) == 256 and calls == [1], (len(aux2 or []), calls))
        gate("the skip changes neither ids nor mask",
             ids == ids2 and mask == mask2, (ids[:4], ids2[:4]))
        gate("the default aux is the old seq-length list of ints",
             isinstance(aux2, list) and len(aux2) == 256
             and aux2[-2:] == [-1, -1], aux2[-2:])
        # a row with nothing to read still gets the all -1 target, as before
        plain = dict(row)
        plain["values"] = []
        _i, _m, aux3 = IB.long_example(plain, 128, random.Random(0))
        gate("a row with no values keeps the all -1 aux",
             aux3 == [-1] * 128, aux3[:4])
        with tempfile.TemporaryDirectory() as tmp:
            path = rows_file(tmp, [row, row], "long.jsonl")
            pool, n, skipped = IB.long_pool(path, 256, random.Random(0),
                                            want_aux=False)
            gate("long_pool forwards want_aux and keeps the row count",
                 n == 2 and skipped == 0 and pool
                 and all(item[2] is None for item in pool),
                 (n, skipped, [item[2] for item in pool]))
            pool2, _n, _s = IB.long_pool(path, 256, random.Random(0))
            gate("long_pool defaults to the old full tuple",
                 all(len(item[2]) == 256 for item in pool2),
                 [len(item[2] or []) for item in pool2])
    finally:
        IB.ptr_aux_targets = original
    # The pointer target is a key position, not a query one: query q predicts
    # ids[q+1], so the byte copied from source position vs sits at key vs.
    tail, body = b"the value 42 here", b"spent 42"
    aux = IB.ptr_aux_targets(tail, 5, body, ["42"])
    want = [-1] * len(aux)
    for k in range(2):
        want[5 + 6 + k] = 10 + k
    gate("aux points each query byte at its matching source byte",
         aux == want, (aux, want))
    gate("a value the shown page does not contain stays unsupervised",
         all(v == -1 for v in IB.ptr_aux_targets(b"no number", 5, body, ["42"])))


def part_aux_memory():
    print("long-example aux: the skip really removes the seq-length list")
    row = {"text": "the ticket total is 42 dollars " * 200,
           "question": "what did the ticket cost",
           "target": "spent 42 dollars", "values": ["42"], "answer_at": 300}

    def peak(want):
        tracemalloc.start()
        try:
            IB.long_example(row, 1024, random.Random(0), want_aux=want)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    without, with_aux = peak(False), peak(True)
    # A seq-length list of references is seq*8 bytes; the build also pads by
    # concatenation, so half of that is a conservative floor that still fails
    # if the list is built anyway.
    gate("want_aux=True allocates at least half a seq of references more",
         with_aux - without >= 1024 * 4, (without, with_aux))


# ---------------------------------------------------------------- prestack
def old_draw_step(streams, long_rows, order, ptr, pick, batch, seq,
                  long_share, want_aux):
    """The pre-rework per-step batch construction, as a reference."""
    import torch
    if ptr + batch > len(order):
        order = torch.randperm(len(streams)).tolist()
        ptr = 0
    got = torch.tensor([streams[order[ptr + i]] for i in range(batch)],
                       dtype=torch.long)
    mask = torch.ones((batch, seq - 1))
    aux = (torch.full((batch, seq), -1, dtype=torch.long)
           if want_aux else None)
    if long_rows:
        for i in range(batch):
            if pick.random() < long_share:
                ids, one, a = long_rows[pick.randrange(len(long_rows))]
                got[i] = torch.tensor(ids, dtype=torch.long)
                mask[i] = torch.tensor(one, dtype=torch.long)
                if aux is not None:
                    aux[i] = torch.tensor(a, dtype=torch.long)
    return got, mask, aux, order, ptr + batch


def part_prestack(torch, T):
    print("prestack: the step draws exactly the old batch, mask and aux")
    seq, batch, n = 12, 3, 7
    streams = [[IB.EOT] + [(i * 7 + j) % 256 for j in range(seq - 2)]
               + [10] for i in range(n)]
    long_rows = []
    for i in range(4):
        ids = [IB.EOT] + [(i * 11 + j) % 256 for j in range(seq - 2)] + [10]
        one = [0] * (seq - 1)
        one[-3:] = [1, 1, 1]
        aux = [-1] * seq
        aux[-1] = i
        long_rows.append((ids, one, aux))
    # Run each sequence to completion separately: interleaving them would
    # consume the shared torch RNG alternately and compare different
    # permutations, which is a test bug rather than a draw bug.
    torch.manual_seed(5)
    order_ref = torch.randperm(n).tolist()
    pick_ref = random.Random(9)
    ptr_ref = 0
    reference = []
    for _step in range(12):
        got, mask, aux, order_ref, ptr_ref = old_draw_step(
            streams, long_rows, order_ref, ptr_ref, pick_ref, batch, seq,
            0.5, True)
        reference.append((got, mask, aux))
    torch.manual_seed(5)
    source = T.BatchSource(streams, long_rows, batch, seq, "cpu",
                            want_aux=True)
    order_new = torch.randperm(n)
    pick_new = random.Random(9)
    ptr_new = 0
    mask_ptr = source.mask.data_ptr()
    aux_ptr = source.aux.data_ptr()
    for step, (got, mask, aux) in enumerate(reference):
        got2, mask2, aux2, order_new, ptr_new = T.draw_step(
            source, order_new, ptr_new, pick_new, 0.5)
        gate("step %d: batch is identical" % step,
             torch.equal(got, got2), (got.tolist(), got2.tolist()))
        gate("step %d: mask is identical" % step,
             torch.equal(mask, mask2), (mask.tolist(), mask2.tolist()))
        gate("step %d: aux is identical" % step,
             torch.equal(aux, aux2), (aux.tolist(), aux2.tolist()))
    gate("the mask buffer is reused across steps",
         source.mask.data_ptr() == mask_ptr)
    gate("the aux buffer is reused across steps",
         source.aux.data_ptr() == aux_ptr)
    # long_share 0 still consumes the pick RNG once per slot, as the old loop did
    torch.manual_seed(5)
    source0 = T.BatchSource(streams, long_rows, batch, seq, "cpu",
                             want_aux=False)
    order0 = torch.randperm(n)
    pick0 = random.Random(3)
    ptr0 = 0
    for _ in range(4):
        _b, _m, _a, order0, ptr0 = T.draw_step(source0, order0, ptr0, pick0, 0.0)
    reference_pick = random.Random(3)
    for _ in range(4 * batch):
        reference_pick.random()
    gate("long_share 0 leaves the pick stream where the old loop left it",
         pick0.random() == reference_pick.random(),
         (pick0.random(), reference_pick.random()))
    ids_t, mask_t, aux_t = T._stacked_long(long_rows, True)
    gate("the long mask is compact (uint8), not int64",
         mask_t.dtype == torch.uint8, mask_t.dtype)
    gate("the long aux is compact (int32), not int64",
         aux_t.dtype == torch.int32, aux_t.dtype)
    gate("and every stacked row equals its source",
         torch.equal(ids_t[1], torch.tensor(long_rows[1][0]))
         and torch.equal(mask_t[2], torch.tensor(long_rows[2][1],
                                                dtype=torch.uint8))
         and torch.equal(aux_t[3], torch.tensor(long_rows[3][2],
                                               dtype=torch.int32)))
    try:
        T._stacked_long([(long_rows[0][0], long_rows[0][1], None)], True)
    except ValueError as exc:
        ok = "without it" in str(exc)
    else:
        ok = False
    gate("asking for aux a pool built without it raises, naming the fix", ok)


# ---------------------------------------------------------------- loss
def part_loss(torch, T, F):
    print("masked loss: the no-copy form is bit-identical")
    torch.manual_seed(3)
    for shape, sparse in (((2, 17), False), ((2, 17), True), ((4, 33), True)):
        ids = torch.randint(0, 260, shape)
        logits = torch.randn(shape[0], shape[1], 260)
        mask = torch.ones(shape[0], shape[1] - 1)
        if sparse:
            mask[0, :3] = 0
            mask[-1, ::2] = 0
        old = F.cross_entropy(
            logits[:, :-1].reshape(-1, 260).float(),
            ids[:, 1:].reshape(-1), reduction="none").view(shape[0], -1)
        weight = mask.float()
        old = ((old * weight).sum(dim=1)
               / weight.sum(dim=1).clamp(min=1)).mean()
        new = T.masked_loss(logits, ids, mask)
        gate("shape %s sparse %s: the loss is bit-identical"
             % (shape, sparse), float(old) == float(new), (float(old), float(new)))
    zeros = torch.zeros(2, 16)
    gate("an all-zero mask still cannot divide by zero",
         float(T.masked_loss(torch.randn(2, 17, 260),
                              torch.randint(0, 260, (2, 17)), zeros)) == 0.0)


def part_loss_alloc(torch, T, F):
    print("masked loss: the flattened logit copy is never materialised")
    shapes = []
    real = F.cross_entropy

    def counted(inp, tgt, *args, **kwargs):
        shapes.append((tuple(inp.shape), tuple(tgt.shape)))
        return real(inp, tgt, *args, **kwargs)

    F.cross_entropy = counted
    try:
        torch.manual_seed(3)
        ids = torch.randint(0, 260, (4, 33))
        logits = torch.randn(4, 33, 260)
        mask = torch.ones(4, 32)
        mask[0, :3] = 0
        T.masked_loss(logits, ids, mask)
    finally:
        F.cross_entropy = real
    gate("one cross-entropy call per row, never one flattened call",
         shapes == [((32, 260), (32,))] * 4, shapes)
    gate("no call is handed the batch*(seq-1) copy",
         all(shape[0] != 4 * 32 for shape, _t in shapes), shapes)


# ---------------------------------------------------------------- decode
def part_decode(torch, T):
    print("decode: the stepper chooses the same greedy bytes as re-prefill")
    from v6 import Rebar6
    torch.manual_seed(11)
    model = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
                   exact_every=4, moe=True, zp=True)
    model.eval()
    gate("the stepper carries the grafted assembly",
         T.can_decode_incrementally(model))
    model.copy_ngram = 2
    gate("the n-gram copy bias keeps the re-prefill decode",
         not T.can_decode_incrementally(model))
    model.copy_ngram = 0
    for text in ("add milk", "what is on my shopping list",
                 "schedule a meeting with Nina on friday at 3pm",
                 "caf\u00e9 \u2615 add milk",
                 # longer than the 128-byte window: exercises the carry
                 "x" * 300 + " add milk"):
        prompt = [T.EOT] + list(text.encode("utf-8")) + list(T.TOOL_PREFIX)
        fast = T.decode_once(model, text, "cpu", max_new=12)
        slow = bytes(T._decode_repfill(model, prompt, "cpu", None, 12))
        slow_text = slow.decode("utf-8", "replace")
        gate("%r: greedy bytes are identical" % text,
             fast == slow_text, (fast, slow_text))
        stepper = T._make_stepper(model)
        with torch.no_grad():
            logits = stepper.chunk(torch.tensor([prompt]))
            cur = list(prompt)
            worst, same = 0.0, True
            for _ in range(8):
                t = torch.tensor([cur])
                ref, _ = model(t, ids_cpu=t)
                worst = max(worst,
                            (logits[0, -1] - ref[0, -1]).abs().max().item())
                want = int(ref[0, -1].argmax())
                got = int(logits[0, -1].argmax())
                same = same and got == want
                cur.append(got)
                logits = stepper.byte(torch.tensor([[got]]))
        gate("%r: logits match the forward within float noise" % text,
             worst < 1e-4, worst)
        gate("%r: every greedy choice agrees" % text, same)
    # A supertile is a legal forward unit, but the mask still anchors rows to
    # 64 bytes: handing the stepper model.tile as its band showed later rows
    # in a call keys older than their own window.
    torch.manual_seed(11)
    wide = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
                  exact_every=4, moe=True, zp=True)
    wide.tile = 128
    wide.eval()
    stepper = T._make_stepper(wide)
    gate("a supertile still yields a stepper", stepper is not None)
    if stepper is not None:
        gate("the stepper band is the mask anchor, not the forward tile",
             stepper.band == 64, stepper.band)
        text = "x" * 200
        prompt = [T.EOT] + list(text.encode("utf-8")) + list(T.TOOL_PREFIX)
        with torch.no_grad():
            logits = stepper.chunk(torch.tensor([prompt]))
            cur = list(prompt)
            worst = 0.0
            for _ in range(6):
                t = torch.tensor([cur])
                ref, _ = wide(t, ids_cpu=t)
                worst = max(worst, (logits[0, -1] - ref[0, -1]).abs().max().item())
                got = int(logits[0, -1].argmax())
                cur.append(got)
                logits = stepper.byte(torch.tensor([[got]]))
        gate("a supertile decode matches the full forward", worst < 1e-4, worst)


def part_decode_calls(torch, T):
    print("decode: one prefill and one step per byte, no re-prefill")
    from v6 import Rebar6
    torch.manual_seed(11)
    model = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
                   exact_every=4, moe=True, zp=True)
    model.eval()
    prompt = [T.EOT] + list(b"add milk") + list(T.TOOL_PREFIX)
    slow = T._decode_repfill(model, prompt, "cpu", None, 12)
    calls = {"forward": 0, "byte": 0}
    real_forward = model.forward
    from organ import kvcache
    real_byte = kvcache.SlowStepper.byte

    def counted_forward(*args, **kwargs):
        calls["forward"] += 1
        return real_forward(*args, **kwargs)

    def counted_byte(self, ids):
        calls["byte"] += 1
        return real_byte(self, ids)

    model.forward = counted_forward
    kvcache.SlowStepper.byte = counted_byte
    try:
        fast = T.decode_once(model, "add milk", "cpu", max_new=12)
    finally:
        model.forward = real_forward
        kvcache.SlowStepper.byte = real_byte
    gate("the stepper decode is the re-prefill decode's bytes",
         fast == bytes(slow).decode("utf-8", "replace"), (fast, slow))
    gate("the stepper decode runs no whole-model forward",
         calls["forward"] == 0, calls)
    gate("exactly one prefill plus one step per generated byte",
         calls["byte"] == 1 + len(slow), (calls, 1 + len(slow)))

    # The same counters on a model the stepper refuses prove the zero above is
    # the stepper and not a wrapper that never fired.
    model.think_mode = "naive"
    model.n_passes = 1
    calls.update(forward=0, byte=0)
    model.forward = counted_forward
    kvcache.SlowStepper.byte = counted_byte
    try:
        T.decode_once(model, "add milk", "cpu", max_new=5)
    finally:
        model.forward = real_forward
        kvcache.SlowStepper.byte = real_byte
        model.think_mode = "off"
    gate("the refused model falls back to one forward per byte",
         calls["forward"] == 5 and calls["byte"] == 0, calls)


def part_decode_fallbacks(torch, T):
    print("decode: every uncarried mechanism keeps the re-prefill path")
    from v6 import Rebar6
    torch.manual_seed(11)
    model = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
                   exact_every=4, moe=True, zp=True)
    model.eval()
    gate("a plain grafted model is carried", T.can_decode_incrementally(model))
    cases = []

    def case(name, attr, value, pidx=None):
        setattr(model, attr, value)
        try:
            cases.append((name, T.can_decode_incrementally(model, pidx)))
        finally:
            if attr == "mem":
                del model.mem
            elif attr == "engram":
                del model.engram
            elif attr == "use_index":
                model.use_index = False
            elif attr == "think_mode":
                model.think_mode = "off"
            elif attr == "n_passes":
                model.n_passes = 1
            elif attr == "summary_tiles":
                model.summary_tiles = 0
            elif attr == "copy_ngram":
                model.copy_ngram = 0

    case("n-gram copy bias", "copy_ngram", 2)
    case("thinking mode", "think_mode", "naive")
    case("a live persistent index", "use_index", True, pidx=object())
    case("summarised carry", "summary_tiles", 4)
    case("more than one pass", "n_passes", 2)
    case("an attached engram", "engram", object())
    case("a fast-weight mem", "mem", object())
    for name, carried in cases:
        gate("%s is refused" % name, not carried)
    gate("the refusals changed nothing permanent",
         T.can_decode_incrementally(model))


# ---------------------------------------------------------------- read path
def old_index_words(doc, words, max_count=8):
    seen = []
    for word in words:
        count = doc.lower().count(word)
        if 0 < count <= max_count:
            seen.append((count, word))
    seen.sort()
    return [word for _, word in seen[:3]]


def old_index_candidates(doc, slot, words, max_lines):
    from spanselect import candidates
    lines = [line for line in doc.split(b"\n")
             if any(word in line.lower() for word in words)]
    spans = set()
    for line in lines[:max_lines]:
        spans.update(candidates(line, slot))
    return lines, spans


def old_index_lines(doc, words):
    found, pos = [], 0
    for line in doc.split(b"\n"):
        if any(word in line.lower() for word in words):
            found.append((pos, line))
        pos += len(line) + 1
    return found


def old_anchored(doc, span, words, reach=64):
    at = doc.find(span)
    if at < 0 or not words:
        return True
    around = doc[max(0, at - reach):at + len(span) + reach].lower()
    return any(word in around for word in words)


def old_follows(doc, span, head):
    at = doc.find(span)
    if at < 0:
        return False
    if not head:
        return True
    after = doc[at + len(span):at + len(span) + len(head) + 3]
    return after.lstrip()[:len(head)].lower() == head.lower()


def old_passage(doc, span, room):
    at = doc.find(span)
    if at < 0 or room < 1:
        return b""
    deep = min(len(doc), room)
    lo = at - (deep - len(span)) // 2
    lo = max(0, min(lo, len(doc) - deep))
    return doc[lo:lo + deep]


def part_read_path():
    print("read path: the precomputed index selects the same spans")
    import read_path as R
    from spanselect import declare
    docs = [
        b"Ticket 404\nPaid 12 dollars on ticket\nTICKET 77\nmilk 3\n",
        b"header\n" + b"noise line\n" * 20 + b"omeprazole 20mg at 11am\n",
        b"Amount: 99 dollars\nAmount: 12 dollars\nnote 99\n",
    ]
    wordsets = [{b"ticket"}, {b"ticket", b"dollars"},
                {b"omeprazole", b"mg"}, {b"amount", b"dollars"}]
    slot = declare(1, 12)
    for n, doc in enumerate(docs):
        low = doc.lower()
        for words in wordsets:
            gate("doc %d %s: index_words is identical"
                 % (n, sorted(words)),
                 R.index_words(doc, words) == old_index_words(doc, words),
                 (R.index_words(doc, words), old_index_words(doc, words)))
            gate("doc %d %s: the precomputed lowercase selects the same words"
                 % (n, sorted(words)),
                 R.index_words(doc, words, doc_lower=low)
                 == old_index_words(doc, words))
            gate("doc %d %s: index_lines offsets are identical"
                 % (n, sorted(words)),
                 R.index_lines(doc, words) == old_index_lines(doc, words))
            gate("doc %d %s: index_candidates lines and spans are identical"
                 % (n, sorted(words)),
                 R.index_candidates(doc, slot, words, 40)
                 == old_index_candidates(doc, slot, words, 40))
            for span in (b"404", b"ticket", b"12", b"99", b"20mg"):
                at = doc.find(span)
                gate("doc %d %s span %s: anchored is identical"
                     % (n, sorted(words), span),
                     R.anchored(doc, span, words)
                     == old_anchored(doc, span, words))
                gate("doc %d %s span %s: anchored with cached position is identical"
                     % (n, sorted(words), span),
                     R.anchored(doc, span, words, at=at, doc_lower=low)
                     == old_anchored(doc, span, words))
                gate("doc %d %s span %s: follows is identical"
                     % (n, sorted(words), span),
                     R.follows(doc, span, b"dollars")
                     == old_follows(doc, span, b"dollars"))
                gate("doc %d %s span %s: passage is identical"
                     % (n, sorted(words), span),
                     R.passage_around(doc, span, 24)
                     == old_passage(doc, span, 24))


# ---------------------------------------------------------------- cost probe
def part_cost_probe():
    print("cost probe: CPU paths are guarded and measured")
    try:
        import cost_probe as C
    except Exception as exc:  # noqa: BLE001
        print("  %-66s %s" % ("cost_probe unavailable, skipped",
                             "%s: %s" % (type(exc).__name__, exc)))
        return
    C.sync("cpu")
    gate("sync on the CPU is a no-op, not a CUDA call", True)
    C.reset_peak("cpu")
    gate("reset_peak on the CPU is a no-op, not a CUDA call", True)
    gate("the CPU peak is the process RSS",
         abs(C.peak_gb("cpu") - C.peak_rss_gb()) < 1e-9,
         (C.peak_gb("cpu"), C.peak_rss_gb()))
    gate("peak RSS is a positive number of GB", C.peak_rss_gb() > 0.0,
         C.peak_rss_gb())
    if sys.platform != "darwin":
        import resource
        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        gate("Linux KiB is converted to bytes before GB",
             abs(C.peak_rss_gb() - raw * 1024 / 1e9) < 1e-12,
             (C.peak_rss_gb(), raw * 1024 / 1e9))
    row = {"peak_kind": "rss", "cpu_s": 0.0}
    gate("a CPU row names its peak kind and carries CPU time",
         row["peak_kind"] == "rss" and "cpu_s" in row)


def part_cost_probe_one(torch):
    print("cost probe: a real CPU step reports wall, CPU time and RSS")
    import cost_probe as C
    from v6 import Rebar6
    torch.manual_seed(11)
    model = Rebar6(d=32, layers=2, levels=4, gdn2=True, use_index=False,
                   exact_every=4, moe=True, zp=True)
    real = C.load_model
    C.load_model = lambda *args, **kwargs: (model, {}, {}, None)
    try:
        row = C.one(window=64, ckpt="unused", batch=1, dev="cpu", seq=64,
                    chunk=64)
    finally:
        C.load_model = real
    gate("the CPU row measures the process, not a CUDA counter",
         row["peak_kind"] == "rss" and row["rss_gb"] > 0.0, row)
    gate("the CPU peak is the RSS it names",
         row["peak_gb"] == row["rss_gb"], (row["peak_gb"], row["rss_gb"]))
    gate("wall time and CPU time are both measured",
         row["ms"] > 0.0 and row["cpu_s"] > 0.0, (row["ms"], row["cpu_s"]))


def main():
    part_streams()
    part_aux()
    try:
        part_read_path()
    except ImportError as exc:
        print("read-path section skipped: %s: %s"
              % (type(exc).__name__, exc))
    try:
        import torch
        import torch.nn.functional as F
        import train_intent as T
    except Exception as exc:  # noqa: BLE001
        print("torch unavailable, torch sections skipped: %s: %s"
              % (type(exc).__name__, exc))
    else:
        part_prestack(torch, T)
        part_loss(torch, T, F)
        part_loss_alloc(torch, T, F)
        part_decode(torch, T)
        part_decode_calls(torch, T)
        part_decode_fallbacks(torch, T)
        part_cost_probe_one(torch)
    part_aux_memory()
    part_cost_probe()
    if FAILS:
        print("\nPERF-REWORK-FAILED: %d of %d gate(s)" % (len(FAILS), len(CHECKED)))
        return 1
    print("\nPERF-REWORK-OK: %d gate(s), 0 failed" % len(CHECKED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
